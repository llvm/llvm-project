//===-- SparcISelLowering.cpp - Sparc DAG Lowering Implementation ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the interfaces that Sparc uses to lower LLVM code into a
// selection DAG.
//
//===----------------------------------------------------------------------===//

#include "SparcISelLowering.h"
#include "MCTargetDesc/SparcMCTargetDesc.h"
#include "SparcMachineFunctionInfo.h"
#include "SparcRegisterInfo.h"
#include "SparcSelectionDAGInfo.h"
#include "SparcTargetMachine.h"
#include "SparcTargetObjectFile.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/BinaryFormat/ELF.h"
#include "llvm/CodeGen/CallingConvLower.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/CodeGen/SelectionDAG.h"
#include "llvm/CodeGen/SelectionDAGNodes.h"
#include "llvm/CodeGen/TargetLowering.h"
#include "llvm/CodeGen/TargetLoweringObjectFileImpl.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/DiagnosticInfo.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/MC/MCRegister.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/KnownBits.h"
using namespace llvm;


//===----------------------------------------------------------------------===//
// Calling Convention Implementation
//===----------------------------------------------------------------------===//

static const MCPhysReg ArgIs[] = {SP::I0, SP::I1, SP::I2,
                                  SP::I3, SP::I4, SP::I5};

static const MCPhysReg ArgFsCCHalf[] = {
    SP::F0,  SP::F1,  SP::F2,  SP::F3,  SP::F4,  SP::F5,  SP::F6,  SP::F7,
    SP::F8,  SP::F9,  SP::F10, SP::F11, SP::F12, SP::F13, SP::F14, SP::F15,
    SP::F16, SP::F17, SP::F18, SP::F19, SP::F20, SP::F21, SP::F22, SP::F23,
    SP::F24, SP::F25, SP::F26, SP::F27, SP::F28, SP::F29, SP::F30, SP::F31};

static const MCPhysReg ArgFs[] = {
    SP::F1,  SP::F3,  SP::F5,  SP::F7,  SP::F9,  SP::F11, SP::F13, SP::F15,
    SP::F17, SP::F19, SP::F21, SP::F23, SP::F25, SP::F27, SP::F29, SP::F31};

static const MCPhysReg ArgDs[] = {
    SP::D0, SP::D1, SP::D2,  SP::D3,  SP::D4,  SP::D5,  SP::D6,  SP::D7,
    SP::D8, SP::D9, SP::D10, SP::D11, SP::D12, SP::D13, SP::D14, SP::D15};

static const MCPhysReg ArgQs[] = {SP::Q0, SP::Q1, SP::Q2, SP::Q3,
                                  SP::Q4, SP::Q5, SP::Q6, SP::Q7};

static bool CC_Sparc_Assign_SRet(unsigned &ValNo, MVT &ValVT,
                                 MVT &LocVT, CCValAssign::LocInfo &LocInfo,
                                 ISD::ArgFlagsTy &ArgFlags, CCState &State)
{
  assert (ArgFlags.isSRet());

  // Assign SRet argument.
  State.addLoc(CCValAssign::getCustomMem(ValNo, ValVT,
                                         0,
                                         LocVT, LocInfo));
  return true;
}

static bool CC_Sparc_Assign_Split_64(unsigned &ValNo, MVT &ValVT,
                                     MVT &LocVT, CCValAssign::LocInfo &LocInfo,
                                     ISD::ArgFlagsTy &ArgFlags, CCState &State)
{
  static const MCPhysReg RegList[] = {
    SP::I0, SP::I1, SP::I2, SP::I3, SP::I4, SP::I5
  };
  // Try to get first reg.
  if (Register Reg = State.AllocateReg(RegList)) {
    State.addLoc(CCValAssign::getCustomReg(ValNo, ValVT, Reg, LocVT, LocInfo));
  } else {
    // Assign whole thing in stack.
    State.addLoc(CCValAssign::getCustomMem(
        ValNo, ValVT, State.AllocateStack(8, Align(4)), LocVT, LocInfo));
    return true;
  }

  // Try to get second reg.
  if (Register Reg = State.AllocateReg(RegList))
    State.addLoc(CCValAssign::getCustomReg(ValNo, ValVT, Reg, LocVT, LocInfo));
  else
    State.addLoc(CCValAssign::getCustomMem(
        ValNo, ValVT, State.AllocateStack(4, Align(4)), LocVT, LocInfo));
  return true;
}

static bool CC_Sparc_Assign_Ret_Split_64(unsigned &ValNo, MVT &ValVT,
                                         MVT &LocVT, CCValAssign::LocInfo &LocInfo,
                                         ISD::ArgFlagsTy &ArgFlags, CCState &State)
{
  static const MCPhysReg RegList[] = {
    SP::I0, SP::I1, SP::I2, SP::I3, SP::I4, SP::I5
  };

  // Try to get first reg.
  if (Register Reg = State.AllocateReg(RegList))
    State.addLoc(CCValAssign::getCustomReg(ValNo, ValVT, Reg, LocVT, LocInfo));
  else
    return false;

  // Try to get second reg.
  if (Register Reg = State.AllocateReg(RegList))
    State.addLoc(CCValAssign::getCustomReg(ValNo, ValVT, Reg, LocVT, LocInfo));
  else
    return false;

  return true;
}

// Allocate a full-sized argument for the 64-bit ABI.
static bool Analyze_CC_Sparc64_Full(bool IsReturn, unsigned &ValNo, MVT &ValVT,
                                    MVT &LocVT, CCValAssign::LocInfo &LocInfo,
                                    ISD::ArgFlagsTy &ArgFlags, CCState &State) {
  assert((LocVT == MVT::f32 || LocVT == MVT::f128
          || LocVT.getSizeInBits() == 64) &&
         "Can't handle non-64 bits locations");

  // Zero-sized struct arguments are lowered as `i64 inreg`s, and here they get
  // a special treatment:
  // - If there are still free integer registers avaliable, it's lowered as if
  //   it's a normal i64.
  // - After that, the arguments will occupy a f64 register starting from %d12
  //   (SP::D6 in LLVM parlance), but *not* occupy a stack slot.
  // - After the f64 register slots are exhausted, the arguments will not be
  //   allocated at all.
  // This is to match GCC's lowering behavior.
  // See also:
  // https://github.com/llvm/llvm-project/issues/213561#issuecomment-5377850094
  if (!IsReturn && LocVT == MVT::i64 && ArgFlags.isInReg() &&
      State.isAllocated(SP::I5)) {
    MCRegister Reg = State.AllocateReg(ArgDs);
    if (Reg)
      State.addLoc(CCValAssign::getReg(ValNo, ValVT, Reg, LocVT, LocInfo));
    return true;
  }

  // Stack space is allocated for all non-inreg arguments and the first six
  // i64 inreg arguments starting from [%fp+BIAS+128].
  unsigned size      = (LocVT == MVT::f128) ? 16 : 8;
  Align alignment =
      (LocVT == MVT::f128 || ArgFlags.isSplit()) ? Align(16) : Align(8);
  unsigned Offset = State.AllocateStack(size, alignment);
  MCRegister Reg = 0;

  if (LocVT == MVT::i64) {
    // Promote integers to %i0-%i5.
    if (ArgFlags.isSplit() &&
        ((ArgIs[State.getFirstUnallocated(ArgIs)] - SP::I0) % 2 != 0)) {
      // We are receiving a split i128, pad so we have an even-numbered
      // integer register.
      State.AllocateReg(ArgIs);
      State.AllocateReg(ArgDs); // Shadow allocation.
    }

    Reg = State.AllocateReg(ArgIs);
    State.AllocateReg(ArgDs); // Shadow allocation.
  } else if (LocVT == MVT::f32) {
    // Promote floats to %f1, %f3, ...
    Reg = State.AllocateReg(ArgFs);
    State.AllocateReg(ArgIs); // Shadow allocation.
  } else if (LocVT == MVT::f64) {
    // Promote doubles to %d0-%d30. (Which LLVM calls D0-D15).
    Reg = State.AllocateReg(ArgDs);
    State.AllocateReg(ArgIs); // Shadow allocation.
  } else if (LocVT == MVT::f128) {
    // Its I register shadow counterpart is odd-numbered at the moment, pad it.
    if ((ArgIs[State.getFirstUnallocated(ArgIs)] - SP::I0) % 2 != 0) {
      State.AllocateReg(ArgIs);
    }

    // Promote long doubles to %q0-%q28. (Which LLVM calls Q0-Q7).
    Reg = State.AllocateReg(ArgQs);

    // Pad the D registers too to prevent its use.
    MCRegister CorrespondingDReg = SP::D0 + (Reg - SP::Q0) * 2;
    if (CorrespondingDReg != SP::D0 &&
        !State.isAllocated(CorrespondingDReg - 1))
      State.AllocateReg(CorrespondingDReg - 1);

    // Shadow allocation.
    for (int i = 0; i < 2; i++) {
      State.AllocateReg(ArgIs);
    }
  }

  // Promote to register when possible, otherwise use the stack slot.
  if (Reg) {
    State.addLoc(CCValAssign::getReg(ValNo, ValVT, Reg, LocVT, LocInfo));
    return true;
  }

  // Bail out if this is a return CC and we run out of registers to place
  // values into.
  if (IsReturn)
    return false;

  // This argument goes on the stack in an 8-byte slot.
  // When passing floats, LocVT is smaller than 8 bytes. Adjust the offset to
  // the right-aligned float. The first 4 bytes of the stack slot are undefined.
  if (LocVT == MVT::f32)
    Offset += 4;

  State.addLoc(CCValAssign::getMem(ValNo, ValVT, Offset, LocVT, LocInfo));
  return true;
}

// Allocate a half-sized argument for the 64-bit ABI.
//
// This is used when passing { float, int } structs by value in registers.
static bool Analyze_CC_Sparc64_Half(bool IsReturn, unsigned &ValNo, MVT &ValVT,
                                    MVT &LocVT, CCValAssign::LocInfo &LocInfo,
                                    ISD::ArgFlagsTy &ArgFlags, CCState &State) {
  assert(LocVT.getSizeInBits() == 32 && "Can't handle non-32 bits locations");
  unsigned Offset = State.AllocateStack(4, Align(4));

  if (LocVT == MVT::f32 && Offset < 16*8) {
    // Promote floats to %f0-%f31.
    MCRegister Reg = State.AllocateReg(ArgFsCCHalf);
    State.addLoc(CCValAssign::getReg(ValNo, ValVT, Reg, LocVT, LocInfo));

    if ((Reg - SP::F0) % 2 == 0)
      State.AllocateReg(ArgIs); // Shadow allocation.

    return true;
  }

  if (LocVT == MVT::i32 && Offset < 6*8) {
    // Promote integers to %i0-%i5, using half the register.
    // Here we need to split every 64-bit integer registers into its lower/upper
    // halves, so we need some additional tracking beyond what the State
    // provides.
    MCRegister FirstUnallocatedReg = ArgIs[State.getFirstUnallocated(ArgIs)];
    bool NeedNewReg = FirstUnallocatedReg == SP::I0 || Offset % 8 == 0;
    MCRegister Reg = NeedNewReg ? State.AllocateReg(ArgIs)
                                : MCRegister(FirstUnallocatedReg - 1);

    LocVT = MVT::i64;
    LocInfo = CCValAssign::AExt;

    // Set the Custom bit if this i32 goes in the high bits of a register.
    if (NeedNewReg)
      State.addLoc(
          CCValAssign::getCustomReg(ValNo, ValVT, Reg, LocVT, LocInfo));
    else
      State.addLoc(CCValAssign::getReg(ValNo, ValVT, Reg, LocVT, LocInfo));

    State.AllocateReg(ArgFsCCHalf); // Shadow allocation.
    return true;
  }

  // Bail out if this is a return CC and we run out of registers to place
  // values into.
  if (IsReturn)
    return false;

  State.addLoc(CCValAssign::getMem(ValNo, ValVT, Offset, LocVT, LocInfo));
  return true;
}

static bool CC_Sparc64_Full(unsigned &ValNo, MVT &ValVT, MVT &LocVT,
                            CCValAssign::LocInfo &LocInfo,
                            ISD::ArgFlagsTy &ArgFlags, CCState &State) {
  return Analyze_CC_Sparc64_Full(false, ValNo, ValVT, LocVT, LocInfo, ArgFlags,
                                 State);
}

static bool CC_Sparc64_Half(unsigned &ValNo, MVT &ValVT, MVT &LocVT,
                            CCValAssign::LocInfo &LocInfo,
                            ISD::ArgFlagsTy &ArgFlags, CCState &State) {
  return Analyze_CC_Sparc64_Half(false, ValNo, ValVT, LocVT, LocInfo, ArgFlags,
                                 State);
}

static bool RetCC_Sparc64_Full(unsigned &ValNo, MVT &ValVT, MVT &LocVT,
                               CCValAssign::LocInfo &LocInfo,
                               ISD::ArgFlagsTy &ArgFlags, CCState &State) {
  return Analyze_CC_Sparc64_Full(true, ValNo, ValVT, LocVT, LocInfo, ArgFlags,
                                 State);
}

static bool RetCC_Sparc64_Half(unsigned &ValNo, MVT &ValVT, MVT &LocVT,
                               CCValAssign::LocInfo &LocInfo,
                               ISD::ArgFlagsTy &ArgFlags, CCState &State) {
  return Analyze_CC_Sparc64_Half(true, ValNo, ValVT, LocVT, LocInfo, ArgFlags,
                                 State);
}

#define GET_CALLING_CONV_IMPL
#include "SparcGenCallingConv.inc"

// The calling conventions in SparcCallingConv.td are described in terms of the
// callee's register window. This function translates registers to the
// corresponding caller window %o register.
static unsigned toCallerWindow(unsigned Reg) {
  static_assert(SP::I0 + 7 == SP::I7 && SP::O0 + 7 == SP::O7,
                "Unexpected enum");
  if (Reg >= SP::I0 && Reg <= SP::I7)
    return Reg - SP::I0 + SP::O0;
  return Reg;
}

// The 32-bit SPARC ABI passes a long double (fp128) by reference and returns
// it in memory. With soft-float an fp128 argument or return value reaches the
// call lowering as i32 parts, which the calling convention would otherwise
// put in registers. Return true if Arg is such a part. The sret argument of a
// demoted fp128 return has the fp128 return type as its OrigTy.
template <typename ArgT> static bool isSoftFP128Part(const ArgT &Arg) {
  return Arg.OrigTy && Arg.OrigTy->isFP128Ty() && Arg.VT != MVT::f128 &&
         !Arg.Flags.isSRet();
}

bool SparcTargetLowering::CanLowerReturn(
    CallingConv::ID CallConv, MachineFunction &MF, bool isVarArg,
    const SmallVectorImpl<ISD::OutputArg> &Outs, LLVMContext &Context,
    const Type *RetTy) const {
  if (!Subtarget->is64Bit() &&
      llvm::any_of(Outs, [](const auto &Out) { return isSoftFP128Part(Out); }))
    return false;

  SmallVector<CCValAssign, 16> RVLocs;
  CCState CCInfo(CallConv, isVarArg, MF, RVLocs, Context);
  return CCInfo.CheckReturn(Outs, Subtarget->is64Bit() ? RetCC_Sparc64
                                                       : RetCC_Sparc32);
}

SDValue
SparcTargetLowering::LowerReturn(SDValue Chain, CallingConv::ID CallConv,
                                 bool IsVarArg,
                                 const SmallVectorImpl<ISD::OutputArg> &Outs,
                                 const SmallVectorImpl<SDValue> &OutVals,
                                 const SDLoc &DL, SelectionDAG &DAG) const {
  if (Subtarget->is64Bit())
    return LowerReturn_64(Chain, CallConv, IsVarArg, Outs, OutVals, DL, DAG);
  return LowerReturn_32(Chain, CallConv, IsVarArg, Outs, OutVals, DL, DAG);
}

SDValue
SparcTargetLowering::LowerReturn_32(SDValue Chain, CallingConv::ID CallConv,
                                    bool IsVarArg,
                                    const SmallVectorImpl<ISD::OutputArg> &Outs,
                                    const SmallVectorImpl<SDValue> &OutVals,
                                    const SDLoc &DL, SelectionDAG &DAG) const {
  MachineFunction &MF = DAG.getMachineFunction();

  // CCValAssign - represent the assignment of the return value to locations.
  SmallVector<CCValAssign, 16> RVLocs;

  // CCState - Info about the registers and stack slot.
  CCState CCInfo(CallConv, IsVarArg, DAG.getMachineFunction(), RVLocs,
                 *DAG.getContext());

  // Analyze return values.
  CCInfo.AnalyzeReturn(Outs, RetCC_Sparc32);

  SDValue Glue;
  SmallVector<SDValue, 4> RetOps(1, Chain);
  // Make room for the return address offset.
  RetOps.push_back(SDValue());

  // Copy the result values into the output registers.
  for (unsigned i = 0, realRVLocIdx = 0;
       i != RVLocs.size();
       ++i, ++realRVLocIdx) {
    CCValAssign &VA = RVLocs[i];
    assert(VA.isRegLoc() && "Can only return in registers!");

    SDValue Arg = OutVals[realRVLocIdx];

    if (VA.needsCustom()) {
      assert(VA.getLocVT() == MVT::v2i32);
      // Legalize ret v2i32 -> ret 2 x i32 (Basically: do what would
      // happen by default if this wasn't a legal type)

      SDValue Part0 = DAG.getNode(ISD::EXTRACT_VECTOR_ELT, DL, MVT::i32,
                                  Arg,
                                  DAG.getConstant(0, DL, getVectorIdxTy(DAG.getDataLayout())));
      SDValue Part1 = DAG.getNode(ISD::EXTRACT_VECTOR_ELT, DL, MVT::i32,
                                  Arg,
                                  DAG.getConstant(1, DL, getVectorIdxTy(DAG.getDataLayout())));

      Chain = DAG.getCopyToReg(Chain, DL, VA.getLocReg(), Part0, Glue);
      Glue = Chain.getValue(1);
      RetOps.push_back(DAG.getRegister(VA.getLocReg(), VA.getLocVT()));
      VA = RVLocs[++i]; // skip ahead to next loc
      Chain = DAG.getCopyToReg(Chain, DL, VA.getLocReg(), Part1,
                               Glue);
    } else
      Chain = DAG.getCopyToReg(Chain, DL, VA.getLocReg(), Arg, Glue);

    // Guarantee that all emitted copies are stuck together with flags.
    Glue = Chain.getValue(1);
    RetOps.push_back(DAG.getRegister(VA.getLocReg(), VA.getLocVT()));
  }

  unsigned RetAddrOffset = 8; // Call Inst + Delay Slot
  // If the function returns a struct, copy the SRetReturnReg to I0. This
  // covers both an explicit sret parameter and a return value that was
  // demoted to sret because it does not fit in the return registers.
  SparcMachineFunctionInfo *SFI = MF.getInfo<SparcMachineFunctionInfo>();
  if (Register Reg = SFI->getSRetReturnReg()) {
    auto PtrVT = getPointerTy(DAG.getDataLayout());
    SDValue Val = DAG.getCopyFromReg(Chain, DL, Reg, PtrVT);
    Chain = DAG.getCopyToReg(Chain, DL, SP::I0, Val, Glue);
    Glue = Chain.getValue(1);
    RetOps.push_back(DAG.getRegister(SP::I0, PtrVT));

    // A zero-sized return value, e.g. an empty struct or union, is returned
    // without an unimp instruction after the call, so there is nothing for the
    // return to skip over.
    const Function &F = MF.getFunction();
    Type *RetType =
        F.hasStructRetAttr() ? F.getParamStructRetType(0) : F.getReturnType();
    if (!RetType->isEmptyTy())
      RetAddrOffset = 12; // CallInst + Delay Slot + Unimp
  }

  RetOps[0] = Chain;  // Update chain.
  RetOps[1] = DAG.getConstant(RetAddrOffset, DL, MVT::i32);

  // Add the glue if we have it.
  if (Glue.getNode())
    RetOps.push_back(Glue);

  return DAG.getNode(SPISD::RET_GLUE, DL, MVT::Other, RetOps);
}

// Lower return values for the 64-bit ABI.
// Return values are passed the exactly the same way as function arguments.
SDValue
SparcTargetLowering::LowerReturn_64(SDValue Chain, CallingConv::ID CallConv,
                                    bool IsVarArg,
                                    const SmallVectorImpl<ISD::OutputArg> &Outs,
                                    const SmallVectorImpl<SDValue> &OutVals,
                                    const SDLoc &DL, SelectionDAG &DAG) const {
  // CCValAssign - represent the assignment of the return value to locations.
  SmallVector<CCValAssign, 16> RVLocs;

  // CCState - Info about the registers and stack slot.
  CCState CCInfo(CallConv, IsVarArg, DAG.getMachineFunction(), RVLocs,
                 *DAG.getContext());

  // Analyze return values.
  CCInfo.AnalyzeReturn(Outs, RetCC_Sparc64);

  SDValue Glue;
  SmallVector<SDValue, 4> RetOps(1, Chain);

  // The second operand on the return instruction is the return address offset.
  // The return address is always %i7+8 with the 64-bit ABI.
  RetOps.push_back(DAG.getConstant(8, DL, MVT::i32));

  // Copy the result values into the output registers.
  for (unsigned i = 0; i != RVLocs.size(); ++i) {
    CCValAssign &VA = RVLocs[i];
    assert(VA.isRegLoc() && "Can only return in registers!");
    SDValue OutVal = OutVals[i];

    // Integer return values must be sign or zero extended by the callee.
    switch (VA.getLocInfo()) {
    case CCValAssign::Full: break;
    case CCValAssign::SExt:
      OutVal = DAG.getNode(ISD::SIGN_EXTEND, DL, VA.getLocVT(), OutVal);
      break;
    case CCValAssign::ZExt:
      OutVal = DAG.getNode(ISD::ZERO_EXTEND, DL, VA.getLocVT(), OutVal);
      break;
    case CCValAssign::AExt:
      OutVal = DAG.getNode(ISD::ANY_EXTEND, DL, VA.getLocVT(), OutVal);
      break;
    default:
      llvm_unreachable("Unknown loc info!");
    }

    // The custom bit on an i32 return value indicates that it should be passed
    // in the high bits of the register.
    if (VA.getValVT() == MVT::i32 && VA.needsCustom()) {
      OutVal = DAG.getNode(ISD::SHL, DL, MVT::i64, OutVal,
                           DAG.getConstant(32, DL, MVT::i32));

      // The next value may go in the low bits of the same register.
      // Handle both at once.
      if (i+1 < RVLocs.size() && RVLocs[i+1].getLocReg() == VA.getLocReg()) {
        SDValue NV = DAG.getNode(ISD::ZERO_EXTEND, DL, MVT::i64, OutVals[i+1]);
        OutVal = DAG.getNode(ISD::OR, DL, MVT::i64, OutVal, NV);
        // Skip the next value, it's already done.
        ++i;
      }
    }

    Chain = DAG.getCopyToReg(Chain, DL, VA.getLocReg(), OutVal, Glue);

    // Guarantee that all emitted copies are stuck together with flags.
    Glue = Chain.getValue(1);
    RetOps.push_back(DAG.getRegister(VA.getLocReg(), VA.getLocVT()));
  }

  RetOps[0] = Chain;  // Update chain.

  // Add the flag if we have it.
  if (Glue.getNode())
    RetOps.push_back(Glue);

  return DAG.getNode(SPISD::RET_GLUE, DL, MVT::Other, RetOps);
}

SDValue SparcTargetLowering::LowerFormalArguments(
    SDValue Chain, CallingConv::ID CallConv, bool IsVarArg,
    const SmallVectorImpl<ISD::InputArg> &Ins, const SDLoc &DL,
    SelectionDAG &DAG, SmallVectorImpl<SDValue> &InVals) const {
  if (Subtarget->is64Bit())
    return LowerFormalArguments_64(Chain, CallConv, IsVarArg, Ins,
                                   DL, DAG, InVals);
  return LowerFormalArguments_32(Chain, CallConv, IsVarArg, Ins,
                                 DL, DAG, InVals);
}

/// LowerFormalArguments32 - V8 uses a very simple ABI, where all values are
/// passed in either one or two GPRs, including FP values.  TODO: we should
/// pass FP values in FP registers for fastcc functions.
SDValue SparcTargetLowering::LowerFormalArguments_32(
    SDValue Chain, CallingConv::ID CallConv, bool isVarArg,
    const SmallVectorImpl<ISD::InputArg> &OrigIns, const SDLoc &dl,
    SelectionDAG &DAG, SmallVectorImpl<SDValue> &InVals) const {
  MachineFunction &MF = DAG.getMachineFunction();
  MachineRegisterInfo &RegInfo = MF.getRegInfo();
  SparcMachineFunctionInfo *FuncInfo = MF.getInfo<SparcMachineFunctionInfo>();
  EVT PtrVT = getPointerTy(DAG.getDataLayout());

  // With soft-float, an fp128 argument comes as i32 parts, but it is passed
  // by reference. Lower its address as a single argument, and load the parts
  // from it below. SoftFP128Parts holds the parts for each such argument.
  SmallVector<ISD::InputArg, 16> CollapsedIns;
  SmallVector<SmallVector<ISD::InputArg, 4>, 4> SoftFP128Parts;
  SmallVector<bool, 16> IsSoftFP128Ptr;
  bool HasSoftFP128 =
      llvm::any_of(OrigIns, [](const auto &In) { return isSoftFP128Part(In); });
  if (HasSoftFP128) {
    for (unsigned i = 0, e = OrigIns.size(); i != e;) {
      if (!isSoftFP128Part(OrigIns[i])) {
        CollapsedIns.push_back(OrigIns[i]);
        IsSoftFP128Ptr.push_back(false);
        ++i;
        continue;
      }
      // Each fp128 value has its own reference, also within an aggregate,
      // so take the parts of one 16-byte value.
      ISD::InputArg Ptr = OrigIns[i];
      SoftFP128Parts.emplace_back();
      for (unsigned Size = 0; Size != 16; ++i) {
        assert(i != e && isSoftFP128Part(OrigIns[i]) &&
               OrigIns[i].OrigArgIndex == Ptr.OrigArgIndex &&
               "Incomplete fp128 argument");
        SoftFP128Parts.back().push_back(OrigIns[i]);
        Size += OrigIns[i].VT.getStoreSize();
      }
      ISD::ArgFlagsTy Flags;
      Flags.setPointer();
      Flags.setOrigAlign(Align(4));
      Ptr.Flags = Flags;
      Ptr.VT = MVT::i32;
      Ptr.ArgVT = MVT::i32;
      Ptr.OrigTy = PointerType::getUnqual(*DAG.getContext());
      Ptr.PartOffset = 0;
      CollapsedIns.push_back(Ptr);
      IsSoftFP128Ptr.push_back(true);
    }
  }
  const SmallVectorImpl<ISD::InputArg> &Ins =
      HasSoftFP128 ? CollapsedIns : OrigIns;

  // Assign locations to all of the incoming arguments.
  SmallVector<CCValAssign, 16> ArgLocs;
  CCState CCInfo(CallConv, isVarArg, DAG.getMachineFunction(), ArgLocs,
                 *DAG.getContext());
  CCInfo.AnalyzeFormalArguments(Ins, CC_Sparc32);

  const unsigned StackOffset = 92;
  bool IsLittleEndian = DAG.getDataLayout().isLittleEndian();

  unsigned InIdx = 0;
  for (unsigned i = 0, e = ArgLocs.size(); i != e; ++i, ++InIdx) {
    CCValAssign &VA = ArgLocs[i];
    EVT LocVT = VA.getLocVT();

    if (Ins[InIdx].Flags.isSRet()) {
      if (InIdx != 0)
        report_fatal_error("sparc only supports sret on the first parameter");
      // Get SRet from [%fp+64].
      int FrameIdx = MF.getFrameInfo().CreateFixedObject(4, 64, true);
      SDValue FIPtr = DAG.getFrameIndex(FrameIdx, MVT::i32);
      SDValue Arg =
          DAG.getLoad(MVT::i32, dl, Chain, FIPtr, MachinePointerInfo());
      InVals.push_back(Arg);
      continue;
    }

    SDValue Arg;
    if (VA.isRegLoc()) {
      if (VA.needsCustom()) {
        assert(VA.getLocVT() == MVT::f64 || VA.getLocVT() == MVT::v2i32);

        Register VRegHi = RegInfo.createVirtualRegister(&SP::IntRegsRegClass);
        MF.getRegInfo().addLiveIn(VA.getLocReg(), VRegHi);
        SDValue HiVal = DAG.getCopyFromReg(Chain, dl, VRegHi, MVT::i32);

        assert(i+1 < e);
        CCValAssign &NextVA = ArgLocs[++i];

        SDValue LoVal;
        if (NextVA.isMemLoc()) {
          int FrameIdx = MF.getFrameInfo().
            CreateFixedObject(4, StackOffset+NextVA.getLocMemOffset(),true);
          SDValue FIPtr = DAG.getFrameIndex(FrameIdx, MVT::i32);
          LoVal = DAG.getLoad(MVT::i32, dl, Chain, FIPtr, MachinePointerInfo());
        } else {
          Register loReg = MF.addLiveIn(NextVA.getLocReg(),
                                        &SP::IntRegsRegClass);
          LoVal = DAG.getCopyFromReg(Chain, dl, loReg, MVT::i32);
        }

        if (IsLittleEndian)
          std::swap(LoVal, HiVal);

        SDValue WholeValue =
          DAG.getNode(ISD::BUILD_PAIR, dl, MVT::i64, LoVal, HiVal);
        WholeValue = DAG.getNode(ISD::BITCAST, dl, VA.getLocVT(), WholeValue);
        InVals.push_back(WholeValue);
        continue;
      }
      Register VReg = RegInfo.createVirtualRegister(&SP::IntRegsRegClass);
      MF.getRegInfo().addLiveIn(VA.getLocReg(), VReg);
      Arg = DAG.getCopyFromReg(Chain, dl, VReg, MVT::i32);
      if (VA.getLocInfo() != CCValAssign::Indirect) {
        if (VA.getLocVT() == MVT::f32)
          Arg = DAG.getNode(ISD::BITCAST, dl, MVT::f32, Arg);
        else if (VA.getLocVT() != MVT::i32) {
          Arg = DAG.getNode(ISD::AssertSext, dl, MVT::i32, Arg,
                            DAG.getValueType(VA.getLocVT()));
          Arg = DAG.getNode(ISD::TRUNCATE, dl, VA.getLocVT(), Arg);
        }
        InVals.push_back(Arg);
        continue;
      }
    } else {
      assert(VA.isMemLoc());

      unsigned Offset = VA.getLocMemOffset() + StackOffset;

      if (VA.needsCustom()) {
        assert(VA.getValVT() == MVT::f64 || VA.getValVT() == MVT::v2i32);
        // If it is double-word aligned, just load.
        if (Offset % 8 == 0) {
          int FI = MF.getFrameInfo().CreateFixedObject(8, Offset, true);
          SDValue FIPtr = DAG.getFrameIndex(FI, PtrVT);
          SDValue Load = DAG.getLoad(VA.getValVT(), dl, Chain, FIPtr,
                                     MachinePointerInfo());
          InVals.push_back(Load);
          continue;
        }

        int FI = MF.getFrameInfo().CreateFixedObject(4, Offset, true);
        SDValue FIPtr = DAG.getFrameIndex(FI, PtrVT);
        SDValue HiVal =
            DAG.getLoad(MVT::i32, dl, Chain, FIPtr, MachinePointerInfo());
        int FI2 = MF.getFrameInfo().CreateFixedObject(4, Offset + 4, true);
        SDValue FIPtr2 = DAG.getFrameIndex(FI2, PtrVT);

        SDValue LoVal =
            DAG.getLoad(MVT::i32, dl, Chain, FIPtr2, MachinePointerInfo());

        if (IsLittleEndian)
          std::swap(LoVal, HiVal);

        SDValue WholeValue =
            DAG.getNode(ISD::BUILD_PAIR, dl, MVT::i64, LoVal, HiVal);
        WholeValue = DAG.getNode(ISD::BITCAST, dl, VA.getValVT(), WholeValue);
        InVals.push_back(WholeValue);
        continue;
      }

      int FI = MF.getFrameInfo().CreateFixedObject(LocVT.getSizeInBits() / 8,
                                                   Offset, true);
      SDValue FIPtr = DAG.getFrameIndex(FI, PtrVT);
      SDValue Load = DAG.getLoad(LocVT, dl, Chain, FIPtr,
                                 MachinePointerInfo::getFixedStack(MF, FI));
      if (VA.getLocInfo() != CCValAssign::Indirect) {
        InVals.push_back(Load);
        continue;
      }
      Arg = Load;
    }

    assert(VA.getLocInfo() == CCValAssign::Indirect);

    SDValue ArgValue =
        DAG.getLoad(VA.getValVT(), dl, Chain, Arg, MachinePointerInfo());
    InVals.push_back(ArgValue);

    unsigned ArgIndex = Ins[InIdx].OrigArgIndex;
    assert(Ins[InIdx].PartOffset == 0);
    while (i + 1 != e && Ins[InIdx + 1].OrigArgIndex == ArgIndex) {
      CCValAssign &PartVA = ArgLocs[i + 1];
      unsigned PartOffset = Ins[InIdx + 1].PartOffset;
      SDValue Address = DAG.getMemBasePlusOffset(
          ArgValue, TypeSize::getFixed(PartOffset), dl);
      InVals.push_back(DAG.getLoad(PartVA.getValVT(), dl, Chain, Address,
                                   MachinePointerInfo()));
      ++i;
      ++InIdx;
    }
  }

  if (HasSoftFP128) {
    SmallVector<SDValue, 16> CollapsedVals;
    CollapsedVals.swap(InVals);
    for (unsigned i = 0, P = 0, e = CollapsedVals.size(); i != e; ++i) {
      if (!IsSoftFP128Ptr[i]) {
        InVals.push_back(CollapsedVals[i]);
        continue;
      }
      unsigned Offset = 0;
      for (const ISD::InputArg &Part : SoftFP128Parts[P++]) {
        SDValue Addr = DAG.getMemBasePlusOffset(CollapsedVals[i],
                                                TypeSize::getFixed(Offset), dl);
        InVals.push_back(
            DAG.getLoad(Part.VT, dl, Chain, Addr, MachinePointerInfo()));
        Offset += Part.VT.getStoreSize();
      }
    }
  }

  // Ins[0] is an sret argument both for an explicit sret parameter and for a
  // return value that was demoted to sret.
  if (!Ins.empty() && Ins[0].Flags.isSRet()) {
    // Copy the SRet Argument to SRetReturnReg.
    SparcMachineFunctionInfo *SFI = MF.getInfo<SparcMachineFunctionInfo>();
    Register Reg = SFI->getSRetReturnReg();
    if (!Reg) {
      Reg = MF.getRegInfo().createVirtualRegister(&SP::IntRegsRegClass);
      SFI->setSRetReturnReg(Reg);
    }
    SDValue Copy = DAG.getCopyToReg(DAG.getEntryNode(), dl, Reg, InVals[0]);
    Chain = DAG.getNode(ISD::TokenFactor, dl, MVT::Other, Copy, Chain);
  }

  // Store remaining ArgRegs to the stack if this is a varargs function.
  if (isVarArg) {
    static const MCPhysReg ArgRegs[] = {
      SP::I0, SP::I1, SP::I2, SP::I3, SP::I4, SP::I5
    };
    unsigned NumAllocated = CCInfo.getFirstUnallocated(ArgRegs);
    const MCPhysReg *CurArgReg = ArgRegs+NumAllocated, *ArgRegEnd = ArgRegs+6;
    unsigned ArgOffset = CCInfo.getStackSize();
    if (NumAllocated == 6)
      ArgOffset += StackOffset;
    else {
      assert(!ArgOffset);
      ArgOffset = 68+4*NumAllocated;
    }

    // Remember the vararg offset for the va_start implementation.
    FuncInfo->setVarArgsFrameOffset(ArgOffset);

    std::vector<SDValue> OutChains;

    for (; CurArgReg != ArgRegEnd; ++CurArgReg) {
      Register VReg = RegInfo.createVirtualRegister(&SP::IntRegsRegClass);
      MF.getRegInfo().addLiveIn(*CurArgReg, VReg);
      SDValue Arg = DAG.getCopyFromReg(DAG.getRoot(), dl, VReg, MVT::i32);

      int FrameIdx = MF.getFrameInfo().CreateFixedObject(4, ArgOffset,
                                                         true);
      SDValue FIPtr = DAG.getFrameIndex(FrameIdx, MVT::i32);

      OutChains.push_back(
          DAG.getStore(DAG.getRoot(), dl, Arg, FIPtr, MachinePointerInfo()));
      ArgOffset += 4;
    }

    if (!OutChains.empty()) {
      OutChains.push_back(Chain);
      Chain = DAG.getNode(ISD::TokenFactor, dl, MVT::Other, OutChains);
    }
  }

  return Chain;
}

// Lower formal arguments for the 64 bit ABI.
SDValue SparcTargetLowering::LowerFormalArguments_64(
    SDValue Chain, CallingConv::ID CallConv, bool IsVarArg,
    const SmallVectorImpl<ISD::InputArg> &Ins, const SDLoc &DL,
    SelectionDAG &DAG, SmallVectorImpl<SDValue> &InVals) const {
  MachineFunction &MF = DAG.getMachineFunction();

  // Analyze arguments according to CC_Sparc64.
  SmallVector<CCValAssign, 16> ArgLocs;
  CCState CCInfo(CallConv, IsVarArg, DAG.getMachineFunction(), ArgLocs,
                 *DAG.getContext());
  CCInfo.AnalyzeFormalArguments(Ins, CC_Sparc64);

  // The argument array begins at %fp+BIAS+128, after the register save area.
  const unsigned ArgArea = 128;

  for (const CCValAssign &VA : ArgLocs) {
    if (VA.isRegLoc()) {
      // This argument is passed in a register.
      // All integer register arguments are promoted by the caller to i64.

      // Create a virtual register for the promoted live-in value.
      Register VReg = MF.addLiveIn(VA.getLocReg(),
                                   getRegClassFor(VA.getLocVT()));
      SDValue Arg = DAG.getCopyFromReg(Chain, DL, VReg, VA.getLocVT());

      // Get the high bits for i32 struct elements.
      if (VA.getValVT() == MVT::i32 && VA.needsCustom())
        Arg = DAG.getNode(ISD::SRL, DL, VA.getLocVT(), Arg,
                          DAG.getConstant(32, DL, MVT::i32));

      // The caller promoted the argument, so insert an Assert?ext SDNode so we
      // won't promote the value again in this function.
      switch (VA.getLocInfo()) {
      case CCValAssign::SExt:
        Arg = DAG.getNode(ISD::AssertSext, DL, VA.getLocVT(), Arg,
                          DAG.getValueType(VA.getValVT()));
        break;
      case CCValAssign::ZExt:
        Arg = DAG.getNode(ISD::AssertZext, DL, VA.getLocVT(), Arg,
                          DAG.getValueType(VA.getValVT()));
        break;
      default:
        break;
      }

      // Truncate the register down to the argument type.
      if (VA.isExtInLoc())
        Arg = DAG.getNode(ISD::TRUNCATE, DL, VA.getValVT(), Arg);

      InVals.push_back(Arg);
      continue;
    }

    // The registers are exhausted. This argument was passed on the stack.
    assert(VA.isMemLoc());
    // The CC_Sparc64_Full/Half functions compute stack offsets relative to the
    // beginning of the arguments area at %fp+BIAS+128.
    unsigned Offset = VA.getLocMemOffset() + ArgArea;
    unsigned ValSize = VA.getValVT().getSizeInBits() / 8;
    // Adjust offset for extended arguments, SPARC is big-endian.
    // The caller will have written the full slot with extended bytes, but we
    // prefer our own extending loads.
    if (VA.isExtInLoc())
      Offset += 8 - ValSize;
    int FI = MF.getFrameInfo().CreateFixedObject(ValSize, Offset, true);
    InVals.push_back(
        DAG.getLoad(VA.getValVT(), DL, Chain,
                    DAG.getFrameIndex(FI, getPointerTy(MF.getDataLayout())),
                    MachinePointerInfo::getFixedStack(MF, FI)));
  }

  if (!IsVarArg)
    return Chain;

  // This function takes variable arguments, some of which may have been passed
  // in registers %i0-%i5. Variable floating point arguments are never passed
  // in floating point registers. They go on %i0-%i5 or on the stack like
  // integer arguments.
  //
  // The va_start intrinsic needs to know the offset to the first variable
  // argument.
  unsigned ArgOffset = CCInfo.getStackSize();
  SparcMachineFunctionInfo *FuncInfo = MF.getInfo<SparcMachineFunctionInfo>();
  // Skip the 128 bytes of register save area.
  FuncInfo->setVarArgsFrameOffset(ArgOffset + ArgArea +
                                  Subtarget->getStackPointerBias());

  // Save the variable arguments that were passed in registers.
  // The caller is required to reserve stack space for 6 arguments regardless
  // of how many arguments were actually passed.
  SmallVector<SDValue, 8> OutChains;
  for (; ArgOffset < 6*8; ArgOffset += 8) {
    Register VReg = MF.addLiveIn(SP::I0 + ArgOffset/8, &SP::I64RegsRegClass);
    SDValue VArg = DAG.getCopyFromReg(Chain, DL, VReg, MVT::i64);
    int FI = MF.getFrameInfo().CreateFixedObject(8, ArgOffset + ArgArea, true);
    auto PtrVT = getPointerTy(MF.getDataLayout());
    OutChains.push_back(
        DAG.getStore(Chain, DL, VArg, DAG.getFrameIndex(FI, PtrVT),
                     MachinePointerInfo::getFixedStack(MF, FI)));
  }

  if (!OutChains.empty())
    Chain = DAG.getNode(ISD::TokenFactor, DL, MVT::Other, OutChains);

  return Chain;
}

// Check whether any of the argument registers are reserved
static bool isAnyArgRegReserved(const SparcRegisterInfo *TRI,
                                const MachineFunction &MF) {
  // The register window design means that outgoing parameters at O*
  // will appear in the callee as I*.
  // Be conservative and check both sides of the register names.
  bool Outgoing =
      llvm::any_of(SP::GPROutgoingArgRegClass, [TRI, &MF](MCPhysReg r) {
        return TRI->isReservedReg(MF, r);
      });
  bool Incoming =
      llvm::any_of(SP::GPRIncomingArgRegClass, [TRI, &MF](MCPhysReg r) {
        return TRI->isReservedReg(MF, r);
      });
  return Outgoing || Incoming;
}

static void emitReservedArgRegCallError(const MachineFunction &MF) {
  const Function &F = MF.getFunction();
  F.getContext().diagnose(DiagnosticInfoUnsupported{
      F, ("SPARC doesn't support"
          " function calls if any of the argument registers is reserved.")});
}

SDValue
SparcTargetLowering::LowerCall(TargetLowering::CallLoweringInfo &CLI,
                               SmallVectorImpl<SDValue> &InVals) const {
  if (Subtarget->is64Bit())
    return LowerCall_64(CLI, InVals);
  return LowerCall_32(CLI, InVals);
}

static bool hasReturnsTwiceAttr(SelectionDAG &DAG, SDValue Callee,
                                const CallBase *Call) {
  if (Call)
    return Call->hasFnAttr(Attribute::ReturnsTwice);

  const Function *CalleeFn = nullptr;
  if (GlobalAddressSDNode *G = dyn_cast<GlobalAddressSDNode>(Callee)) {
    CalleeFn = dyn_cast<Function>(G->getGlobal());
  } else if (ExternalSymbolSDNode *E =
             dyn_cast<ExternalSymbolSDNode>(Callee)) {
    const Function &Fn = DAG.getMachineFunction().getFunction();
    const Module *M = Fn.getParent();
    const char *CalleeName = E->getSymbol();
    CalleeFn = M->getFunction(CalleeName);
  }

  if (!CalleeFn)
    return false;
  return CalleeFn->hasFnAttribute(Attribute::ReturnsTwice);
}

/// IsEligibleForTailCallOptimization - Check whether the call is eligible
/// for tail call optimization.
bool SparcTargetLowering::IsEligibleForTailCallOptimization(
    CCState &CCInfo, CallLoweringInfo &CLI, MachineFunction &MF) const {

  auto &Outs = CLI.Outs;
  auto &Caller = MF.getFunction();

  // Do not tail call opt functions with "disable-tail-calls" attribute.
  if (Caller.getFnAttribute("disable-tail-calls").getValueAsString() == "true")
    return false;

  // Do not tail call opt if the stack is used to pass parameters.
  // 64-bit targets have a slightly higher limit since the ABI requires
  // to allocate some space even when all the parameters fit inside registers.
  unsigned StackSizeLimit = Subtarget->is64Bit() ? 48 : 0;
  if (CCInfo.getStackSize() > StackSizeLimit)
    return false;

  // Do not tail call opt if either the callee or caller returns
  // a struct and the other does not. On 32-bit SPARC the caller's
  // return value may have been demoted to sret, in which case it has
  // an SRetReturnReg but no sret attribute.
  const SparcMachineFunctionInfo *SFI = MF.getInfo<SparcMachineFunctionInfo>();
  bool CallerSRet = Caller.hasStructRetAttr() || SFI->getSRetReturnReg();
  bool CalleeSRet = !Outs.empty() && Outs[0].Flags.isSRet();
  if (CallerSRet != CalleeSRet)
    return false;

  // Byval parameters hand the function a pointer directly into the stack area
  // we want to reuse during a tail call.
  for (auto &Arg : Outs)
    if (Arg.Flags.isByVal())
      return false;

  return true;
}

// Lower a call for the 32-bit ABI.
SDValue
SparcTargetLowering::LowerCall_32(TargetLowering::CallLoweringInfo &CLI,
                                  SmallVectorImpl<SDValue> &InVals) const {
  SelectionDAG &DAG                     = CLI.DAG;
  SDLoc &dl                             = CLI.DL;
  SmallVectorImpl<ISD::OutputArg> &Outs = CLI.Outs;
  SmallVectorImpl<SDValue> &OutVals     = CLI.OutVals;
  SmallVectorImpl<ISD::InputArg> &Ins   = CLI.Ins;
  SDValue Chain                         = CLI.Chain;
  SDValue Callee                        = CLI.Callee;
  bool &isTailCall                      = CLI.IsTailCall;
  CallingConv::ID CallConv              = CLI.CallConv;
  bool isVarArg                         = CLI.IsVarArg;
  MachineFunction &MF = DAG.getMachineFunction();
  LLVMContext &Ctx = *DAG.getContext();
  EVT PtrVT = getPointerTy(MF.getDataLayout());

  // With soft-float, store each fp128 argument, which comes as i32 parts, in
  // a stack slot and pass its address instead, as the ABI requires.
  bool PassesSoftFP128 = false;
  if (llvm::any_of(Outs,
                   [](const auto &Out) { return isSoftFP128Part(Out); })) {
    SmallVector<ISD::OutputArg, 16> NewOuts;
    SmallVector<SDValue, 16> NewOutVals;
    SmallVector<SDValue, 8> Stores;
    for (unsigned i = 0, e = Outs.size(); i != e;) {
      if (!isSoftFP128Part(Outs[i])) {
        NewOuts.push_back(Outs[i]);
        NewOutVals.push_back(OutVals[i]);
        ++i;
        continue;
      }
      SDValue Slot = DAG.CreateStackTemporary(TypeSize::getFixed(16), Align(8));
      int FI = cast<FrameIndexSDNode>(Slot)->getIndex();
      // Each fp128 value has its own slot, also within an aggregate, so
      // store the parts of one 16-byte value.
      ISD::OutputArg Ptr = Outs[i];
      for (unsigned Offset = 0; Offset != 16; ++i) {
        assert(i != e && isSoftFP128Part(Outs[i]) &&
               Outs[i].OrigArgIndex == Ptr.OrigArgIndex &&
               "Incomplete fp128 argument");
        SDValue Addr =
            DAG.getMemBasePlusOffset(Slot, TypeSize::getFixed(Offset), dl);
        Stores.push_back(
            DAG.getStore(Chain, dl, OutVals[i], Addr,
                         MachinePointerInfo::getFixedStack(MF, FI, Offset)));
        Offset += Outs[i].VT.getStoreSize();
      }
      ISD::ArgFlagsTy Flags;
      if (Ptr.Flags.isVarArg())
        Flags.setVarArg();
      Flags.setPointer();
      Flags.setOrigAlign(Align(4));
      Ptr.Flags = Flags;
      Ptr.VT = MVT::i32;
      Ptr.ArgVT = MVT::i32;
      Ptr.OrigTy = PointerType::getUnqual(Ctx);
      Ptr.PartOffset = 0;
      NewOuts.push_back(Ptr);
      NewOutVals.push_back(Slot);
    }
    Chain = DAG.getNode(ISD::TokenFactor, dl, MVT::Other, Stores);
    Outs.swap(NewOuts);
    OutVals.swap(NewOutVals);
    PassesSoftFP128 = true;
  }

  // A libcall that returns fp128 with soft-float has its result as i32 parts
  // in Ins. It returns the value in memory like a function returning a
  // struct, so pass the address of a stack slot for it.
  SDValue SoftFP128RetSlot;
  if (!Ins.empty() && isSoftFP128Part(Ins[0]))
    SoftFP128RetSlot =
        DAG.CreateStackTemporary(TypeSize::getFixed(16), Align(8));

  // Analyze operands of the call, assigning locations to each operand.
  SmallVector<CCValAssign, 16> ArgLocs;
  CCState CCInfo(CallConv, isVarArg, DAG.getMachineFunction(), ArgLocs,
                 *DAG.getContext());
  CCInfo.AnalyzeCallOperands(Outs, CC_Sparc32);

  // The stack slots above belong to the caller's frame.
  if (PassesSoftFP128 || SoftFP128RetSlot)
    isTailCall = false;
  isTailCall = isTailCall && IsEligibleForTailCallOptimization(
                                 CCInfo, CLI, DAG.getMachineFunction());
  if (!isTailCall && CLI.CB && CLI.CB->isMustTailCall())
    reportFatalInternalError("failed to perform tail call elimination on a "
                             "call site marked musttail");

  // Get the size of the outgoing arguments stack space requirement.
  unsigned ArgsSize = CCInfo.getStackSize();

  // Keep stack frames 8-byte aligned.
  ArgsSize = (ArgsSize+7) & ~7;

  MachineFrameInfo &MFI = DAG.getMachineFunction().getFrameInfo();

  // Create local copies for byval args.
  SmallVector<SDValue, 8> ByValArgs;
  for (unsigned i = 0,  e = Outs.size(); i != e; ++i) {
    ISD::ArgFlagsTy Flags = Outs[i].Flags;
    if (!Flags.isByVal())
      continue;

    SDValue Arg = OutVals[i];
    unsigned Size = Flags.getByValSize();
    Align Alignment = Flags.getNonZeroByValAlign();

    if (Size > 0U) {
      int FI = MFI.CreateStackObject(Size, Alignment, false);
      SDValue FIPtr = DAG.getFrameIndex(FI, getPointerTy(DAG.getDataLayout()));
      SDValue SizeNode = DAG.getConstant(Size, dl, MVT::i32);

      Chain =
          DAG.getMemcpy(Chain, dl, FIPtr, Arg, SizeNode, Alignment, Alignment,
                        false,        // isVolatile,
                        (Size <= 32), // AlwaysInline if size <= 32,
                        /*CI=*/nullptr, std::nullopt, MachinePointerInfo(),
                        MachinePointerInfo());
      ByValArgs.push_back(FIPtr);
    }
    else {
      SDValue nullVal;
      ByValArgs.push_back(nullVal);
    }
  }

  assert(!isTailCall || ArgsSize == 0);

  if (!isTailCall)
    Chain = DAG.getCALLSEQ_START(Chain, ArgsSize, 0, dl);

  SmallVector<std::pair<unsigned, SDValue>, 8> RegsToPass;
  SmallVector<SDValue, 8> MemOpChains;

  const unsigned StackOffset = 92;
  bool hasStructRetAttr = false;
  unsigned SRetArgSize = 0;
  // Walk the register/memloc assignments, inserting copies/loads.
  for (unsigned i = 0, realArgIdx = 0, byvalArgIdx = 0, e = ArgLocs.size();
       i != e;
       ++i, ++realArgIdx) {
    CCValAssign &VA = ArgLocs[i];
    SDValue Arg = OutVals[realArgIdx];

    ISD::ArgFlagsTy Flags = Outs[realArgIdx].Flags;

    // Use local copy if it is a byval arg.
    if (Flags.isByVal()) {
      Arg = ByValArgs[byvalArgIdx++];
      if (!Arg) {
        continue;
      }
    }

    // Promote the value if needed.
    switch (VA.getLocInfo()) {
    default: llvm_unreachable("Unknown loc info!");
    case CCValAssign::Full:
    case CCValAssign::Indirect:
      break;
    case CCValAssign::SExt:
      Arg = DAG.getNode(ISD::SIGN_EXTEND, dl, VA.getLocVT(), Arg);
      break;
    case CCValAssign::ZExt:
      Arg = DAG.getNode(ISD::ZERO_EXTEND, dl, VA.getLocVT(), Arg);
      break;
    case CCValAssign::AExt:
      Arg = DAG.getNode(ISD::ANY_EXTEND, dl, VA.getLocVT(), Arg);
      break;
    case CCValAssign::BCvt:
      Arg = DAG.getNode(ISD::BITCAST, dl, VA.getLocVT(), Arg);
      break;
    }

    if (Flags.isSRet()) {
      assert(VA.needsCustom());

      if (isTailCall)
        continue;

      // store SRet argument in %sp+64
      SDValue StackPtr = DAG.getRegister(SP::O6, MVT::i32);
      SDValue PtrOff = DAG.getIntPtrConstant(64, dl);
      PtrOff = DAG.getNode(ISD::ADD, dl, MVT::i32, StackPtr, PtrOff);
      MemOpChains.push_back(
          DAG.getStore(Chain, dl, Arg, PtrOff, MachinePointerInfo()));
      hasStructRetAttr = true;
      // sret only allowed on first argument
      assert(Outs[realArgIdx].OrigArgIndex == 0);
      SRetArgSize =
          DAG.getDataLayout().getTypeAllocSize(CLI.getArgs()[0].IndirectType);
      continue;
    }

    if (VA.needsCustom()) {
      assert(VA.getLocVT() == MVT::f64 || VA.getLocVT() == MVT::v2i32);

      if (VA.isMemLoc()) {
        unsigned Offset = VA.getLocMemOffset() + StackOffset;
        // if it is double-word aligned, just store.
        if (Offset % 8 == 0) {
          SDValue StackPtr = DAG.getRegister(SP::O6, MVT::i32);
          SDValue PtrOff = DAG.getIntPtrConstant(Offset, dl);
          PtrOff = DAG.getNode(ISD::ADD, dl, MVT::i32, StackPtr, PtrOff);
          MemOpChains.push_back(
              DAG.getStore(Chain, dl, Arg, PtrOff, MachinePointerInfo()));
          continue;
        }
      }

      if (VA.getLocVT() == MVT::f64) {
        // Move from the float value from float registers into the
        // integer registers.
        if (ConstantFPSDNode *C = dyn_cast<ConstantFPSDNode>(Arg))
          Arg = bitcastConstantFPToInt(C, dl, DAG);
        else
          Arg = DAG.getNode(ISD::BITCAST, dl, MVT::v2i32, Arg);
      }

      SDValue Part0 = DAG.getNode(ISD::EXTRACT_VECTOR_ELT, dl, MVT::i32,
                                  Arg,
                                  DAG.getConstant(0, dl, getVectorIdxTy(DAG.getDataLayout())));
      SDValue Part1 = DAG.getNode(ISD::EXTRACT_VECTOR_ELT, dl, MVT::i32,
                                  Arg,
                                  DAG.getConstant(1, dl, getVectorIdxTy(DAG.getDataLayout())));

      if (VA.isRegLoc()) {
        RegsToPass.push_back(std::make_pair(VA.getLocReg(), Part0));
        assert(i+1 != e);
        CCValAssign &NextVA = ArgLocs[++i];
        if (NextVA.isRegLoc()) {
          RegsToPass.push_back(std::make_pair(NextVA.getLocReg(), Part1));
        } else {
          // Store the second part in stack.
          unsigned Offset = NextVA.getLocMemOffset() + StackOffset;
          SDValue StackPtr = DAG.getRegister(SP::O6, MVT::i32);
          SDValue PtrOff = DAG.getIntPtrConstant(Offset, dl);
          PtrOff = DAG.getNode(ISD::ADD, dl, MVT::i32, StackPtr, PtrOff);
          MemOpChains.push_back(
              DAG.getStore(Chain, dl, Part1, PtrOff, MachinePointerInfo()));
        }
      } else {
        unsigned Offset = VA.getLocMemOffset() + StackOffset;
        // Store the first part.
        SDValue StackPtr = DAG.getRegister(SP::O6, MVT::i32);
        SDValue PtrOff = DAG.getIntPtrConstant(Offset, dl);
        PtrOff = DAG.getNode(ISD::ADD, dl, MVT::i32, StackPtr, PtrOff);
        MemOpChains.push_back(
            DAG.getStore(Chain, dl, Part0, PtrOff, MachinePointerInfo()));
        // Store the second part.
        PtrOff = DAG.getIntPtrConstant(Offset + 4, dl);
        PtrOff = DAG.getNode(ISD::ADD, dl, MVT::i32, StackPtr, PtrOff);
        MemOpChains.push_back(
            DAG.getStore(Chain, dl, Part1, PtrOff, MachinePointerInfo()));
      }
      continue;
    }

    if (VA.getLocInfo() == CCValAssign::Indirect) {
      // Store the argument in a stack slot and pass its address.
      unsigned ArgIndex = Outs[realArgIdx].OrigArgIndex;
      assert(Outs[realArgIdx].PartOffset == 0);

      EVT SlotVT;
      if (i + 1 != e && Outs[realArgIdx + 1].OrigArgIndex == ArgIndex) {
        Type *OrigArgType = CLI.Args[ArgIndex].Ty;
        EVT OrigArgVT = getValueType(MF.getDataLayout(), OrigArgType);
        MVT PartVT =
            getRegisterTypeForCallingConv(Ctx, CLI.CallConv, OrigArgVT);
        unsigned N =
            getNumRegistersForCallingConv(Ctx, CLI.CallConv, OrigArgVT);
        SlotVT = EVT::getIntegerVT(Ctx, PartVT.getSizeInBits() * N);
      } else {
        SlotVT = Outs[realArgIdx].VT;
      }

      SDValue SpillSlot = DAG.CreateStackTemporary(SlotVT);
      int FI = cast<FrameIndexSDNode>(SpillSlot)->getIndex();
      MemOpChains.push_back(
          DAG.getStore(Chain, dl, Arg, SpillSlot,
                       MachinePointerInfo::getFixedStack(MF, FI)));
      // If the original argument was split (e.g. f128), we need
      // to store all parts of it here (and pass just one address).
      while (i + 1 != e && Outs[realArgIdx + 1].OrigArgIndex == ArgIndex) {
        SDValue PartValue = OutVals[realArgIdx + 1];
        unsigned PartOffset = Outs[realArgIdx + 1].PartOffset;
        SDValue Address = DAG.getMemBasePlusOffset(
            DAG.getFrameIndex(FI, PtrVT), TypeSize::getFixed(PartOffset), dl);
        MemOpChains.push_back(
            DAG.getStore(Chain, dl, PartValue, Address,
                         MachinePointerInfo::getFixedStack(MF, FI)));
        assert((PartOffset + PartValue.getValueType().getStoreSize() <=
                SlotVT.getStoreSize()) &&
               "Not enough space for argument part!");
        ++i;
        ++realArgIdx;
      }

      Arg = SpillSlot;
    }

    // Arguments that can be passed on register must be kept at
    // RegsToPass vector
    if (VA.isRegLoc()) {
      if (VA.getLocVT() != MVT::f32) {
        RegsToPass.push_back(std::make_pair(VA.getLocReg(), Arg));
        continue;
      }
      Arg = DAG.getNode(ISD::BITCAST, dl, MVT::i32, Arg);
      RegsToPass.push_back(std::make_pair(VA.getLocReg(), Arg));
      continue;
    }

    assert(VA.isMemLoc());

    // Create a store off the stack pointer for this argument.
    SDValue StackPtr = DAG.getRegister(SP::O6, MVT::i32);
    SDValue PtrOff = DAG.getIntPtrConstant(VA.getLocMemOffset() + StackOffset,
                                           dl);
    PtrOff = DAG.getNode(ISD::ADD, dl, MVT::i32, StackPtr, PtrOff);
    MemOpChains.push_back(
        DAG.getStore(Chain, dl, Arg, PtrOff, MachinePointerInfo()));
  }

  if (SoftFP128RetSlot) {
    // Store the address of the slot for the result in %sp+64.
    SDValue StackPtr = DAG.getRegister(SP::O6, MVT::i32);
    SDValue PtrOff = DAG.getNode(ISD::ADD, dl, MVT::i32, StackPtr,
                                 DAG.getIntPtrConstant(64, dl));
    MemOpChains.push_back(DAG.getStore(Chain, dl, SoftFP128RetSlot, PtrOff,
                                       MachinePointerInfo()));
    hasStructRetAttr = true;
    SRetArgSize = 16;
  }

  // Emit all stores, make sure the occur before any copies into physregs.
  if (!MemOpChains.empty())
    Chain = DAG.getNode(ISD::TokenFactor, dl, MVT::Other, MemOpChains);

  // Build a sequence of copy-to-reg nodes chained together with token
  // chain and flag operands which copy the outgoing args into registers.
  // The InGlue in necessary since all emitted instructions must be
  // stuck together.
  SDValue InGlue;
  for (const auto &[OrigReg, N] : RegsToPass) {
    Register Reg = isTailCall ? OrigReg : toCallerWindow(OrigReg);
    Chain = DAG.getCopyToReg(Chain, dl, Reg, N, InGlue);
    InGlue = Chain.getValue(1);
  }

  bool hasReturnsTwice = hasReturnsTwiceAttr(DAG, Callee, CLI.CB);

  // If the callee is a GlobalAddress node (quite common, every direct call is)
  // turn it into a TargetGlobalAddress node so that legalize doesn't hack it.
  // Likewise ExternalSymbol -> TargetExternalSymbol.
  if (GlobalAddressSDNode *G = dyn_cast<GlobalAddressSDNode>(Callee))
    Callee = DAG.getTargetGlobalAddress(G->getGlobal(), dl, MVT::i32, 0);
  else if (ExternalSymbolSDNode *E = dyn_cast<ExternalSymbolSDNode>(Callee))
    Callee = DAG.getTargetExternalSymbol(E->getSymbol(), MVT::i32);

  // Returns a chain & a flag for retval copy to use
  SDVTList NodeTys = DAG.getVTList(MVT::Other, MVT::Glue);
  SmallVector<SDValue, 8> Ops;
  Ops.push_back(Chain);
  Ops.push_back(Callee);
  if (hasStructRetAttr)
    Ops.push_back(DAG.getTargetConstant(SRetArgSize, dl, MVT::i32));
  for (const auto &[OrigReg, N] : RegsToPass) {
    Register Reg = isTailCall ? OrigReg : toCallerWindow(OrigReg);
    Ops.push_back(DAG.getRegister(Reg, N.getValueType()));
  }

  // Add a register mask operand representing the call-preserved registers.
  const SparcRegisterInfo *TRI = Subtarget->getRegisterInfo();
  const uint32_t *Mask =
      ((hasReturnsTwice)
           ? TRI->getRTCallPreservedMask(CallConv)
           : TRI->getCallPreservedMask(DAG.getMachineFunction(), CallConv));

  if (isAnyArgRegReserved(TRI, MF))
    emitReservedArgRegCallError(MF);

  assert(Mask && "Missing call preserved mask for calling convention");
  Ops.push_back(DAG.getRegisterMask(Mask));

  if (InGlue.getNode())
    Ops.push_back(InGlue);

  if (isTailCall) {
    DAG.getMachineFunction().getFrameInfo().setHasTailCall();
    return DAG.getNode(SPISD::TAIL_CALL, dl, MVT::Other, Ops);
  }

  Chain = DAG.getNode(SPISD::CALL, dl, NodeTys, Ops);
  InGlue = Chain.getValue(1);

  Chain = DAG.getCALLSEQ_END(Chain, ArgsSize, 0, InGlue, dl);
  InGlue = Chain.getValue(1);

  if (SoftFP128RetSlot) {
    // Load the parts of the result from the slot. The parts are in memory
    // order, as for an argument.
    int FI = cast<FrameIndexSDNode>(SoftFP128RetSlot)->getIndex();
    SmallVector<SDValue, 4> LoadChains;
    unsigned Offset = 0;
    for (const ISD::InputArg &In : Ins) {
      SDValue Addr = DAG.getMemBasePlusOffset(SoftFP128RetSlot,
                                              TypeSize::getFixed(Offset), dl);
      SDValue Load =
          DAG.getLoad(In.VT, dl, Chain, Addr,
                      MachinePointerInfo::getFixedStack(MF, FI, Offset));
      InVals.push_back(Load);
      LoadChains.push_back(Load.getValue(1));
      Offset += In.VT.getStoreSize();
    }
    return DAG.getNode(ISD::TokenFactor, dl, MVT::Other, LoadChains);
  }

  // Assign locations to each value returned by this call.
  SmallVector<CCValAssign, 16> RVLocs;
  CCState RVInfo(CallConv, isVarArg, DAG.getMachineFunction(), RVLocs,
                 *DAG.getContext());

  RVInfo.AnalyzeCallResult(Ins, RetCC_Sparc32);

  // Copy all of the result registers out of their specified physreg.
  for (unsigned i = 0; i != RVLocs.size(); ++i) {
    assert(RVLocs[i].isRegLoc() && "Can only return in registers!");
    if (RVLocs[i].getLocVT() == MVT::v2i32) {
      SDValue Vec = DAG.getNode(ISD::UNDEF, dl, MVT::v2i32);
      SDValue Lo = DAG.getCopyFromReg(
          Chain, dl, toCallerWindow(RVLocs[i++].getLocReg()), MVT::i32, InGlue);
      Chain = Lo.getValue(1);
      InGlue = Lo.getValue(2);
      Vec = DAG.getNode(ISD::INSERT_VECTOR_ELT, dl, MVT::v2i32, Vec, Lo,
                        DAG.getConstant(0, dl, MVT::i32));
      SDValue Hi = DAG.getCopyFromReg(
          Chain, dl, toCallerWindow(RVLocs[i].getLocReg()), MVT::i32, InGlue);
      Chain = Hi.getValue(1);
      InGlue = Hi.getValue(2);
      Vec = DAG.getNode(ISD::INSERT_VECTOR_ELT, dl, MVT::v2i32, Vec, Hi,
                        DAG.getConstant(1, dl, MVT::i32));
      InVals.push_back(Vec);
    } else {
      Chain =
          DAG.getCopyFromReg(Chain, dl, toCallerWindow(RVLocs[i].getLocReg()),
                             RVLocs[i].getValVT(), InGlue)
              .getValue(1);
      InGlue = Chain.getValue(2);
      InVals.push_back(Chain.getValue(0));
    }
  }

  return Chain;
}

// FIXME? Maybe this could be a TableGen attribute on some registers and
// this table could be generated automatically from RegInfo.
Register SparcTargetLowering::getRegisterByName(const char* RegName, LLT VT,
                                                const MachineFunction &MF) const {
  StringRef Name(RegName);
  Name.consume_front("%");
  Register Reg = StringSwitch<Register>(Name)
                     .Cases({"r24", "i0"}, SP::I0)
                     .Cases({"r25", "i1"}, SP::I1)
                     .Cases({"r26", "i2"}, SP::I2)
                     .Cases({"r27", "i3"}, SP::I3)
                     .Cases({"r28", "i4"}, SP::I4)
                     .Cases({"r29", "i5"}, SP::I5)
                     .Cases({"r30", "i6", "fp"}, SP::I6)
                     .Cases({"r31", "i7"}, SP::I7)
                     .Cases({"r8", "o0"}, SP::O0)
                     .Cases({"r9", "o1"}, SP::O1)
                     .Cases({"r10", "o2"}, SP::O2)
                     .Cases({"r11", "o3"}, SP::O3)
                     .Cases({"r12", "o4"}, SP::O4)
                     .Cases({"r13", "o5"}, SP::O5)
                     .Cases({"r14", "o6", "sp"}, SP::O6)
                     .Cases({"r15", "o7"}, SP::O7)
                     .Cases({"r16", "l0"}, SP::L0)
                     .Cases({"r17", "l1"}, SP::L1)
                     .Cases({"r18", "l2"}, SP::L2)
                     .Cases({"r19", "l3"}, SP::L3)
                     .Cases({"r20", "l4"}, SP::L4)
                     .Cases({"r21", "l5"}, SP::L5)
                     .Cases({"r22", "l6"}, SP::L6)
                     .Cases({"r23", "l7"}, SP::L7)
                     .Cases({"r0", "g0"}, SP::G0)
                     .Cases({"r1", "g1"}, SP::G1)
                     .Cases({"r2", "g2"}, SP::G2)
                     .Cases({"r3", "g3"}, SP::G3)
                     .Cases({"r4", "g4"}, SP::G4)
                     .Cases({"r5", "g5"}, SP::G5)
                     .Cases({"r6", "g6"}, SP::G6)
                     .Cases({"r7", "g7"}, SP::G7)
                     .Default(0);

  // If we're directly referencing register names
  // (e.g in GCC C extension `register int r asm("g1");`),
  // make sure that said register is in the reserve list.
  const SparcRegisterInfo *TRI = Subtarget->getRegisterInfo();
  if (!TRI->isReservedReg(MF, Reg))
    Reg = Register();

  return Reg;
}

// Fixup floating point arguments in the ... part of a varargs call.
//
// The SPARC v9 ABI requires that floating point arguments are treated the same
// as integers when calling a varargs function. This does not apply to the
// fixed arguments that are part of the function's prototype.
//
// This function post-processes a CCValAssign array created by
// AnalyzeCallOperands().
static void fixupVariableFloatArgs(SmallVectorImpl<CCValAssign> &ArgLocs,
                                   ArrayRef<ISD::OutputArg> Outs) {
  for (CCValAssign &VA : ArgLocs) {
    MVT ValTy = VA.getLocVT();
    // C promotes float to double when calling varargs functions, but an f32
    // can still come from a small integer vector.
    if (!VA.isRegLoc() ||
        (ValTy != MVT::f32 && ValTy != MVT::f64 && ValTy != MVT::f128))
      continue;
    // The fixed arguments to a varargs function still go in FP registers.
    if (!Outs[VA.getValNo()].Flags.isVarArg())
      continue;
    // Leave alone the floats from structs (inreg), which use half a slot.
    if (ValTy == MVT::f32 && Outs[VA.getValNo()].Flags.isInReg())
      continue;

    // This floating point argument should be reassigned.
    // Determine the offset into the argument array.
    unsigned Offset;
    if (ValTy == MVT::f32)
      // Floats are right-aligned in their 8-byte slot: %f1, %f3, ...
      Offset = 8 * ((VA.getLocReg() - SP::F0) / 2);
    else if (ValTy == MVT::f64)
      Offset = 8 * (VA.getLocReg() - SP::D0);
    else
      Offset = 16 * (VA.getLocReg() - SP::Q0);
    assert(Offset < 16*8 && "Offset out of range, bad register enum?");

    if (Offset < 6*8) {
      // This argument should go in %i0-%i5.
      unsigned IReg = SP::I0 + Offset/8;
      if (ValTy == MVT::f32)
        // Low bits of the register. LowerCall_64 bitconverts to i32 and
        // extends to i64.
        VA = CCValAssign::getReg(VA.getValNo(), VA.getValVT(), IReg, MVT::i64,
                                 CCValAssign::BCvt);
      else if (ValTy == MVT::f64)
        // Full register, just bitconvert into i64.
        VA = CCValAssign::getReg(VA.getValNo(), VA.getValVT(), IReg, MVT::i64,
                                 CCValAssign::BCvt);
      else {
        assert(ValTy == MVT::f128 && "Unexpected type!");
        // Full register, just bitconvert into i128 -- We will lower this into
        // two i64s in LowerCall_64.
        VA = CCValAssign::getCustomReg(VA.getValNo(), VA.getValVT(), IReg,
                                       MVT::i128, CCValAssign::BCvt);
      }
    } else {
      // This needs to go to memory, we're out of integer registers. A float is
      // right-aligned in its 8-byte slot.
      if (ValTy == MVT::f32)
        Offset += 4;
      VA = CCValAssign::getMem(VA.getValNo(), VA.getValVT(), Offset,
                               VA.getLocVT(), VA.getLocInfo());
    }
  }
}

// Lower a call for the 64-bit ABI.
SDValue
SparcTargetLowering::LowerCall_64(TargetLowering::CallLoweringInfo &CLI,
                                  SmallVectorImpl<SDValue> &InVals) const {
  SelectionDAG &DAG = CLI.DAG;
  SDLoc DL = CLI.DL;
  SDValue Chain = CLI.Chain;
  auto PtrVT = getPointerTy(DAG.getDataLayout());
  MachineFunction &MF = DAG.getMachineFunction();

  // Analyze operands of the call, assigning locations to each operand.
  SmallVector<CCValAssign, 16> ArgLocs;
  CCState CCInfo(CLI.CallConv, CLI.IsVarArg, DAG.getMachineFunction(), ArgLocs,
                 *DAG.getContext());
  CCInfo.AnalyzeCallOperands(CLI.Outs, CC_Sparc64);

  CLI.IsTailCall = CLI.IsTailCall && IsEligibleForTailCallOptimization(
                                         CCInfo, CLI, DAG.getMachineFunction());
  if (!CLI.IsTailCall && CLI.CB && CLI.CB->isMustTailCall())
    reportFatalInternalError("failed to perform tail call elimination on a "
                             "call site marked musttail");

  // Get the size of the outgoing arguments stack space requirement.
  // The stack offset computed by CC_Sparc64 includes all arguments.
  // Called functions expect 6 argument words to exist in the stack frame, used
  // or not.
  unsigned StackReserved = 6 * 8u;
  unsigned ArgsSize = std::max<unsigned>(StackReserved, CCInfo.getStackSize());

  // Keep stack frames 16-byte aligned.
  ArgsSize = alignTo(ArgsSize, 16);

  // Varargs calls require special treatment.
  if (CLI.IsVarArg)
    fixupVariableFloatArgs(ArgLocs, CLI.Outs);

  assert(!CLI.IsTailCall || ArgsSize == StackReserved);

  // Adjust the stack pointer to make room for the arguments.
  // FIXME: Use hasReservedCallFrame to avoid %sp adjustments around all calls
  // with more than 6 arguments.
  if (!CLI.IsTailCall)
    Chain = DAG.getCALLSEQ_START(Chain, ArgsSize, 0, DL);

  // Collect the set of registers to pass to the function and their values.
  // This will be emitted as a sequence of CopyToReg nodes glued to the call
  // instruction.
  SmallVector<std::pair<Register, SDValue>, 8> RegsToPass;

  // Collect chains from all the memory opeations that copy arguments to the
  // stack. They must follow the stack pointer adjustment above and precede the
  // call instruction itself.
  SmallVector<SDValue, 8> MemOpChains;

  for (unsigned i = 0, e = ArgLocs.size(); i != e; ++i) {
    const CCValAssign &VA = ArgLocs[i];
    SDValue Arg = CLI.OutVals[i];

    // Promote the value if needed.
    switch (VA.getLocInfo()) {
    default:
      llvm_unreachable("Unknown location info!");
    case CCValAssign::Full:
      break;
    case CCValAssign::SExt:
      Arg = DAG.getNode(ISD::SIGN_EXTEND, DL, VA.getLocVT(), Arg);
      break;
    case CCValAssign::ZExt:
      Arg = DAG.getNode(ISD::ZERO_EXTEND, DL, VA.getLocVT(), Arg);
      break;
    case CCValAssign::AExt:
      Arg = DAG.getNode(ISD::ANY_EXTEND, DL, VA.getLocVT(), Arg);
      break;
    case CCValAssign::BCvt:
      // fixupVariableFloatArgs() may pass an f32 in the low bits of an i64
      // register.
      if (VA.getValVT() == MVT::f32 && VA.getLocVT() == MVT::i64) {
        Arg = DAG.getNode(ISD::BITCAST, DL, MVT::i32, Arg);
        Arg = DAG.getNode(ISD::ANY_EXTEND, DL, MVT::i64, Arg);
        break;
      }
      // fixupVariableFloatArgs() may create bitcasts from f128 to i128. But
      // SPARC does not support i128 natively. Lower it into two i64, see below.
      if (!VA.needsCustom() || VA.getValVT() != MVT::f128
          || VA.getLocVT() != MVT::i128)
        Arg = DAG.getNode(ISD::BITCAST, DL, VA.getLocVT(), Arg);
      break;
    }

    if (VA.isRegLoc()) {
      if (VA.needsCustom() && VA.getValVT() == MVT::f128
          && VA.getLocVT() == MVT::i128) {
        // Store and reload into the integer register reg and reg+1.
        unsigned Offset = 8 * (VA.getLocReg() - SP::I0);
        unsigned StackOffset = Offset + Subtarget->getStackPointerBias() + 128;
        SDValue StackPtr = DAG.getRegister(SP::O6, PtrVT);
        SDValue HiPtrOff = DAG.getIntPtrConstant(StackOffset, DL);
        HiPtrOff = DAG.getNode(ISD::ADD, DL, PtrVT, StackPtr, HiPtrOff);
        SDValue LoPtrOff = DAG.getIntPtrConstant(StackOffset + 8, DL);
        LoPtrOff = DAG.getNode(ISD::ADD, DL, PtrVT, StackPtr, LoPtrOff);

        // Store to %sp+BIAS+128+Offset
        SDValue Store =
            DAG.getStore(Chain, DL, Arg, HiPtrOff, MachinePointerInfo());
        // Load into Reg and Reg+1
        SDValue Hi64 =
            DAG.getLoad(MVT::i64, DL, Store, HiPtrOff, MachinePointerInfo());
        SDValue Lo64 =
            DAG.getLoad(MVT::i64, DL, Store, LoPtrOff, MachinePointerInfo());

        Register HiReg = VA.getLocReg();
        Register LoReg = VA.getLocReg() + 1;
        if (!CLI.IsTailCall) {
          HiReg = toCallerWindow(HiReg);
          LoReg = toCallerWindow(LoReg);
        }

        RegsToPass.push_back(std::make_pair(HiReg, Hi64));
        RegsToPass.push_back(std::make_pair(LoReg, Lo64));
        continue;
      }

      // The custom bit on an i32 return value indicates that it should be
      // passed in the high bits of the register.
      if (VA.getValVT() == MVT::i32 && VA.needsCustom()) {
        Arg = DAG.getNode(ISD::SHL, DL, MVT::i64, Arg,
                          DAG.getConstant(32, DL, MVT::i32));

        // The next value may go in the low bits of the same register.
        // Handle both at once.
        if (i+1 < ArgLocs.size() && ArgLocs[i+1].isRegLoc() &&
            ArgLocs[i+1].getLocReg() == VA.getLocReg()) {
          SDValue NV = DAG.getNode(ISD::ZERO_EXTEND, DL, MVT::i64,
                                   CLI.OutVals[i+1]);
          Arg = DAG.getNode(ISD::OR, DL, MVT::i64, Arg, NV);
          // Skip the next value, it's already done.
          ++i;
        }
      }

      Register Reg = VA.getLocReg();
      if (!CLI.IsTailCall)
        Reg = toCallerWindow(Reg);
      RegsToPass.push_back(std::make_pair(Reg, Arg));
      continue;
    }

    assert(VA.isMemLoc());

    // Create a store off the stack pointer for this argument.
    SDValue StackPtr = DAG.getRegister(SP::O6, PtrVT);
    // The argument area starts at %fp+BIAS+128 in the callee frame,
    // %sp+BIAS+128 in ours.
    SDValue PtrOff = DAG.getIntPtrConstant(VA.getLocMemOffset() +
                                           Subtarget->getStackPointerBias() +
                                           128, DL);
    PtrOff = DAG.getNode(ISD::ADD, DL, PtrVT, StackPtr, PtrOff);
    MemOpChains.push_back(
        DAG.getStore(Chain, DL, Arg, PtrOff, MachinePointerInfo()));
  }

  // Emit all stores, make sure they occur before the call.
  if (!MemOpChains.empty())
    Chain = DAG.getNode(ISD::TokenFactor, DL, MVT::Other, MemOpChains);

  // Build a sequence of CopyToReg nodes glued together with token chain and
  // glue operands which copy the outgoing args into registers. The InGlue is
  // necessary since all emitted instructions must be stuck together in order
  // to pass the live physical registers.
  SDValue InGlue;
  for (const auto &[Reg, N] : RegsToPass) {
    Chain = DAG.getCopyToReg(Chain, DL, Reg, N, InGlue);
    InGlue = Chain.getValue(1);
  }

  // If the callee is a GlobalAddress node (quite common, every direct call is)
  // turn it into a TargetGlobalAddress node so that legalize doesn't hack it.
  // Likewise ExternalSymbol -> TargetExternalSymbol.
  SDValue Callee = CLI.Callee;
  bool hasReturnsTwice = hasReturnsTwiceAttr(DAG, Callee, CLI.CB);
  if (GlobalAddressSDNode *G = dyn_cast<GlobalAddressSDNode>(Callee))
    Callee = DAG.getTargetGlobalAddress(G->getGlobal(), DL, PtrVT, 0);
  else if (ExternalSymbolSDNode *E = dyn_cast<ExternalSymbolSDNode>(Callee))
    Callee = DAG.getTargetExternalSymbol(E->getSymbol(), PtrVT);

  // Build the operands for the call instruction itself.
  SmallVector<SDValue, 8> Ops;
  Ops.push_back(Chain);
  Ops.push_back(Callee);
  for (const auto &[Reg, N] : RegsToPass)
    Ops.push_back(DAG.getRegister(Reg, N.getValueType()));

  // Add a register mask operand representing the call-preserved registers.
  const SparcRegisterInfo *TRI = Subtarget->getRegisterInfo();
  const uint32_t *Mask =
      ((hasReturnsTwice) ? TRI->getRTCallPreservedMask(CLI.CallConv)
                         : TRI->getCallPreservedMask(DAG.getMachineFunction(),
                                                     CLI.CallConv));

  if (isAnyArgRegReserved(TRI, MF))
    emitReservedArgRegCallError(MF);

  assert(Mask && "Missing call preserved mask for calling convention");
  Ops.push_back(DAG.getRegisterMask(Mask));

  // Make sure the CopyToReg nodes are glued to the call instruction which
  // consumes the registers.
  if (InGlue.getNode())
    Ops.push_back(InGlue);

  // Now the call itself.
  if (CLI.IsTailCall) {
    DAG.getMachineFunction().getFrameInfo().setHasTailCall();
    return DAG.getNode(SPISD::TAIL_CALL, DL, MVT::Other, Ops);
  }
  SDVTList NodeTys = DAG.getVTList(MVT::Other, MVT::Glue);
  Chain = DAG.getNode(SPISD::CALL, DL, NodeTys, Ops);
  InGlue = Chain.getValue(1);

  // Revert the stack pointer immediately after the call.
  Chain = DAG.getCALLSEQ_END(Chain, ArgsSize, 0, InGlue, DL);
  InGlue = Chain.getValue(1);

  // Now extract the return values. This is more or less the same as
  // LowerFormalArguments_64.

  // Assign locations to each value returned by this call.
  SmallVector<CCValAssign, 16> RVLocs;
  CCState RVInfo(CLI.CallConv, CLI.IsVarArg, DAG.getMachineFunction(), RVLocs,
                 *DAG.getContext());

  // Set inreg flag manually for codegen generated library calls that
  // return float.
  if (CLI.Ins.size() == 1 && CLI.Ins[0].VT == MVT::f32 && !CLI.CB)
    CLI.Ins[0].Flags.setInReg();

  RVInfo.AnalyzeCallResult(CLI.Ins, RetCC_Sparc64);

  // Copy all of the result registers out of their specified physreg.
  for (unsigned i = 0; i != RVLocs.size(); ++i) {
    CCValAssign &VA = RVLocs[i];
    assert(VA.isRegLoc() && "Can only return in registers!");
    unsigned Reg = toCallerWindow(VA.getLocReg());

    // When returning 'inreg {i32, i32 }', two consecutive i32 arguments can
    // reside in the same register in the high and low bits. Reuse the
    // CopyFromReg previous node to avoid duplicate copies.
    SDValue RV;
    if (RegisterSDNode *SrcReg = dyn_cast<RegisterSDNode>(Chain.getOperand(1)))
      if (SrcReg->getReg() == Reg && Chain->getOpcode() == ISD::CopyFromReg)
        RV = Chain.getValue(0);

    // But usually we'll create a new CopyFromReg for a different register.
    if (!RV.getNode()) {
      RV = DAG.getCopyFromReg(Chain, DL, Reg, RVLocs[i].getLocVT(), InGlue);
      Chain = RV.getValue(1);
      InGlue = Chain.getValue(2);
    }

    // Get the high bits for i32 struct elements.
    if (VA.getValVT() == MVT::i32 && VA.needsCustom())
      RV = DAG.getNode(ISD::SRL, DL, VA.getLocVT(), RV,
                       DAG.getConstant(32, DL, MVT::i32));

    // The callee promoted the return value, so insert an Assert?ext SDNode so
    // we won't promote the value again in this function.
    switch (VA.getLocInfo()) {
    case CCValAssign::SExt:
      RV = DAG.getNode(ISD::AssertSext, DL, VA.getLocVT(), RV,
                       DAG.getValueType(VA.getValVT()));
      break;
    case CCValAssign::ZExt:
      RV = DAG.getNode(ISD::AssertZext, DL, VA.getLocVT(), RV,
                       DAG.getValueType(VA.getValVT()));
      break;
    default:
      break;
    }

    // Truncate the register down to the return value type.
    if (VA.isExtInLoc())
      RV = DAG.getNode(ISD::TRUNCATE, DL, VA.getValVT(), RV);

    InVals.push_back(RV);
  }

  return Chain;
}

//===----------------------------------------------------------------------===//
// TargetLowering Implementation
//===----------------------------------------------------------------------===//

TargetLowering::AtomicExpansionKind
SparcTargetLowering::shouldExpandAtomicRMWInIR(const AtomicRMWInst *AI) const {
  if (AI->getOperation() == AtomicRMWInst::Xchg &&
      AI->getType()->getPrimitiveSizeInBits() == 32)
    return AtomicExpansionKind::None; // Uses xchg instruction

  return AtomicExpansionKind::CmpXChg;
}

/// intCondCCodeToRcond - Convert a DAG integer condition code to a SPARC
/// rcond condition.
static SPCC::CondCodes intCondCCodeToRcond(ISD::CondCode CC) {
  switch (CC) {
  default:
    llvm_unreachable("Unknown/unsigned integer condition code!");
  case ISD::SETEQ:
    return SPCC::REG_Z;
  case ISD::SETNE:
    return SPCC::REG_NZ;
  case ISD::SETLT:
    return SPCC::REG_LZ;
  case ISD::SETGT:
    return SPCC::REG_GZ;
  case ISD::SETLE:
    return SPCC::REG_LEZ;
  case ISD::SETGE:
    return SPCC::REG_GEZ;
  }
}

/// IntCondCCodeToICC - Convert a DAG integer condition code to a SPARC ICC
/// condition.
static SPCC::CondCodes IntCondCCodeToICC(ISD::CondCode CC) {
  switch (CC) {
  default: llvm_unreachable("Unknown integer condition code!");
  case ISD::SETEQ:  return SPCC::ICC_E;
  case ISD::SETNE:  return SPCC::ICC_NE;
  case ISD::SETLT:  return SPCC::ICC_L;
  case ISD::SETGT:  return SPCC::ICC_G;
  case ISD::SETLE:  return SPCC::ICC_LE;
  case ISD::SETGE:  return SPCC::ICC_GE;
  case ISD::SETULT: return SPCC::ICC_CS;
  case ISD::SETULE: return SPCC::ICC_LEU;
  case ISD::SETUGT: return SPCC::ICC_GU;
  case ISD::SETUGE: return SPCC::ICC_CC;
  }
}

/// FPCondCCodeToFCC - Convert a DAG floatingp oint condition code to a SPARC
/// FCC condition.
static SPCC::CondCodes FPCondCCodeToFCC(ISD::CondCode CC) {
  switch (CC) {
  default: llvm_unreachable("Unknown fp condition code!");
  case ISD::SETEQ:
  case ISD::SETOEQ: return SPCC::FCC_E;
  case ISD::SETNE:
  case ISD::SETUNE: return SPCC::FCC_NE;
  case ISD::SETLT:
  case ISD::SETOLT: return SPCC::FCC_L;
  case ISD::SETGT:
  case ISD::SETOGT: return SPCC::FCC_G;
  case ISD::SETLE:
  case ISD::SETOLE: return SPCC::FCC_LE;
  case ISD::SETGE:
  case ISD::SETOGE: return SPCC::FCC_GE;
  case ISD::SETULT: return SPCC::FCC_UL;
  case ISD::SETULE: return SPCC::FCC_ULE;
  case ISD::SETUGT: return SPCC::FCC_UG;
  case ISD::SETUGE: return SPCC::FCC_UGE;
  case ISD::SETUO:  return SPCC::FCC_U;
  case ISD::SETO:   return SPCC::FCC_O;
  case ISD::SETONE: return SPCC::FCC_LG;
  case ISD::SETUEQ: return SPCC::FCC_UE;
  }
}

SparcTargetLowering::SparcTargetLowering(const TargetMachine &TM,
                                         const SparcSubtarget &STI)
    : TargetLowering(TM, STI), Subtarget(&STI) {
  MVT PtrVT = Subtarget->is64Bit() ? MVT::i64 : MVT::i32;

  // Instructions which use registers as conditionals examine all the
  // bits (as does the pseudo SELECT_CC expansion). I don't think it
  // matters much whether it's ZeroOrOneBooleanContent, or
  // ZeroOrNegativeOneBooleanContent, so, arbitrarily choose the
  // former.
  setBooleanContents(ZeroOrOneBooleanContent);
  setBooleanVectorContents(ZeroOrOneBooleanContent);

  // Set up the register classes.
  addRegisterClass(MVT::i32, &SP::IntRegsRegClass);
  if (!Subtarget->useSoftFloat()) {
    addRegisterClass(MVT::f32, &SP::FPRegsRegClass);
    addRegisterClass(MVT::f64, &SP::DFPRegsRegClass);
    addRegisterClass(MVT::f128, &SP::QFPRegsRegClass);
  }
  if (Subtarget->is64Bit()) {
    addRegisterClass(MVT::i64, &SP::I64RegsRegClass);
  } else {
    // On 32bit sparc, we define a double-register 32bit register
    // class, as well. This is modeled in LLVM as a 2-vector of i32.
    addRegisterClass(MVT::v2i32, &SP::IntPairRegClass);

    // ...but almost all operations must be expanded, so set that as
    // the default.
    for (unsigned Op = 0; Op < ISD::BUILTIN_OP_END; ++Op) {
      setOperationAction(Op, MVT::v2i32, Expand);
    }
    // Truncating/extending stores/loads are also not supported.
    for (MVT VT : MVT::integer_fixedlen_vector_valuetypes()) {
      setLoadExtAction(ISD::SEXTLOAD, VT, MVT::v2i32, Expand);
      setLoadExtAction(ISD::ZEXTLOAD, VT, MVT::v2i32, Expand);
      setLoadExtAction(ISD::EXTLOAD, VT, MVT::v2i32, Expand);

      setLoadExtAction(ISD::SEXTLOAD, MVT::v2i32, VT, Expand);
      setLoadExtAction(ISD::ZEXTLOAD, MVT::v2i32, VT, Expand);
      setLoadExtAction(ISD::EXTLOAD, MVT::v2i32, VT, Expand);

      setTruncStoreAction(VT, MVT::v2i32, Expand);
      setTruncStoreAction(MVT::v2i32, VT, Expand);
    }
    // However, load and store *are* legal.
    setOperationAction(ISD::LOAD, MVT::v2i32, Legal);
    setOperationAction(ISD::STORE, MVT::v2i32, Legal);
    setOperationAction(ISD::EXTRACT_VECTOR_ELT, MVT::v2i32, Custom);
    setOperationAction(ISD::BUILD_VECTOR, MVT::v2i32, Legal);
    setOperationAction(ISD::BITCAST, MVT::f64, Expand);

    // And we need to promote i64 loads/stores into vector load/store
    setOperationAction(ISD::LOAD, MVT::i64, Custom);
    setOperationAction(ISD::STORE, MVT::i64, Custom);

    // Sadly, this doesn't work:
    //    AddPromotedToType(ISD::LOAD, MVT::i64, MVT::v2i32);
    //    AddPromotedToType(ISD::STORE, MVT::i64, MVT::v2i32);
  }

  // Turn FP extload into load/fpextend
  for (MVT VT : MVT::fp_valuetypes()) {
    setLoadExtAction(ISD::EXTLOAD, VT, MVT::f16, Expand);
    setLoadExtAction(ISD::EXTLOAD, VT, MVT::f32, Expand);
    setLoadExtAction(ISD::EXTLOAD, VT, MVT::f64, Expand);
  }

  // Sparc doesn't have i1 sign extending load
  for (MVT VT : MVT::integer_valuetypes())
    setLoadExtAction(ISD::SEXTLOAD, VT, MVT::i1, Promote);

  // Turn FP truncstore into trunc + store.
  setTruncStoreAction(MVT::f32, MVT::f16, Expand);
  setTruncStoreAction(MVT::f64, MVT::f16, Expand);
  setTruncStoreAction(MVT::f64, MVT::f32, Expand);
  setTruncStoreAction(MVT::f128, MVT::f16, Expand);
  setTruncStoreAction(MVT::f128, MVT::f32, Expand);
  setTruncStoreAction(MVT::f128, MVT::f64, Expand);

  // Custom legalize GlobalAddress nodes into LO/HI parts.
  setOperationAction(ISD::GlobalAddress, PtrVT, Custom);
  setOperationAction(ISD::GlobalTLSAddress, PtrVT, Custom);
  setOperationAction(ISD::ConstantPool, PtrVT, Custom);
  setOperationAction(ISD::BlockAddress, PtrVT, Custom);
  setOperationAction(ISD::JumpTable, PtrVT, Custom);

  // Sparc doesn't have sext_inreg, replace them with shl/sra
  setOperationAction(ISD::SIGN_EXTEND_INREG, MVT::i16, Expand);
  setOperationAction(ISD::SIGN_EXTEND_INREG, MVT::i8 , Expand);
  setOperationAction(ISD::SIGN_EXTEND_INREG, MVT::i1 , Expand);

  // Sparc has no REM or DIVREM operations.
  setOperationAction(ISD::UREM, MVT::i32, Expand);
  setOperationAction(ISD::SREM, MVT::i32, Expand);
  setOperationAction(ISD::SDIVREM, MVT::i32, Expand);
  setOperationAction(ISD::UDIVREM, MVT::i32, Expand);

  // ... nor does SparcV9.
  if (Subtarget->is64Bit()) {
    setOperationAction(ISD::UREM, MVT::i64, Expand);
    setOperationAction(ISD::SREM, MVT::i64, Expand);
    setOperationAction(ISD::SDIVREM, MVT::i64, Expand);
    setOperationAction(ISD::UDIVREM, MVT::i64, Expand);
  }

  // Custom expand fp<->sint
  setOperationAction(ISD::FP_TO_SINT, MVT::i32, Custom);
  setOperationAction(ISD::SINT_TO_FP, MVT::i32, Custom);
  setOperationAction(ISD::FP_TO_SINT, MVT::i64, Custom);
  setOperationAction(ISD::SINT_TO_FP, MVT::i64, Custom);

  // Custom Expand fp<->uint
  setOperationAction(ISD::FP_TO_UINT, MVT::i32, Custom);
  setOperationAction(ISD::UINT_TO_FP, MVT::i32, Custom);
  setOperationAction(ISD::FP_TO_UINT, MVT::i64, Custom);
  setOperationAction(ISD::UINT_TO_FP, MVT::i64, Custom);

  // Lower f16 conversion operations into library calls
  setOperationAction(ISD::FP16_TO_FP, MVT::f32, Expand);
  setOperationAction(ISD::FP_TO_FP16, MVT::f32, Expand);
  setOperationAction(ISD::FP16_TO_FP, MVT::f64, Expand);
  setOperationAction(ISD::FP_TO_FP16, MVT::f64, Expand);
  setOperationAction(ISD::FP16_TO_FP, MVT::f128, Expand);
  setOperationAction(ISD::FP_TO_FP16, MVT::f128, Expand);

  setOperationAction(ISD::BITCAST, MVT::f32,
                     Subtarget->isVIS3() ? Legal : Expand);
  setOperationAction(ISD::BITCAST, MVT::i32,
                     Subtarget->isVIS3() ? Legal : Expand);

  // Sparc has no select or setcc: expand to SELECT_CC.
  setOperationAction(ISD::SELECT, MVT::i32, Expand);
  setOperationAction(ISD::SELECT, MVT::f32, Expand);
  setOperationAction(ISD::SELECT, MVT::f64, Expand);
  setOperationAction(ISD::SELECT, MVT::f128, Expand);

  setOperationAction(ISD::SETCC, MVT::i32, Expand);
  setOperationAction(ISD::SETCC, MVT::f32, Expand);
  setOperationAction(ISD::SETCC, MVT::f64, Expand);
  setOperationAction(ISD::SETCC, MVT::f128, Expand);

  // Sparc doesn't have BRCOND either, it has BR_CC.
  setOperationAction(ISD::BRCOND, MVT::Other, Expand);
  setOperationAction(ISD::BR_JT, MVT::Other, Expand);
  setOperationAction(ISD::BR_CC, MVT::i32, Custom);
  setOperationAction(ISD::BR_CC, MVT::f32, Custom);
  setOperationAction(ISD::BR_CC, MVT::f64, Custom);
  setOperationAction(ISD::BR_CC, MVT::f128, Custom);

  setOperationAction(ISD::SELECT_CC, MVT::i32, Custom);
  setOperationAction(ISD::SELECT_CC, MVT::f32, Custom);
  setOperationAction(ISD::SELECT_CC, MVT::f64, Custom);
  setOperationAction(ISD::SELECT_CC, MVT::f128, Custom);

  setOperationAction(ISD::ADDC, MVT::i32, Legal);
  setOperationAction(ISD::ADDE, MVT::i32, Legal);
  setOperationAction(ISD::SUBC, MVT::i32, Legal);
  setOperationAction(ISD::SUBE, MVT::i32, Legal);

  if (Subtarget->isVIS3()) {
    setOperationAction(ISD::ADDC, MVT::i64, Legal);
    setOperationAction(ISD::ADDE, MVT::i64, Legal);
  }

  if (Subtarget->is64Bit()) {
    setOperationAction(ISD::BITCAST, MVT::f64,
                       Subtarget->isVIS3() ? Legal : Expand);
    setOperationAction(ISD::BITCAST, MVT::i64,
                       Subtarget->isVIS3() ? Legal : Expand);
    setOperationAction(ISD::SELECT, MVT::i64, Expand);
    setOperationAction(ISD::SETCC, MVT::i64, Expand);
    setOperationAction(ISD::BR_CC, MVT::i64, Custom);
    setOperationAction(ISD::SELECT_CC, MVT::i64, Custom);

    setOperationAction(ISD::CTPOP, MVT::i64,
                       Subtarget->usePopc() ? Legal : Expand);
    setOperationAction(ISD::BSWAP, MVT::i64, Custom);
    setOperationAction(ISD::ROTL , MVT::i64, Expand);
    setOperationAction(ISD::ROTR , MVT::i64, Expand);
    setOperationAction(ISD::DYNAMIC_STACKALLOC, MVT::i64, Custom);
  }

  // ATOMICs.
  // Atomics are supported on SparcV9. 32-bit atomics are also
  // supported by some Leon SparcV8 variants. Otherwise, atomics
  // are unsupported.
  //
  // 32-bit V9 code can only use 64-bit atomics under the V8+ ABI, which
  // guarantees that the upper halves of the %g and %o registers are preserved.
  if (Subtarget->isV9()) {
    if (Subtarget->is64Bit() || Subtarget->isV8Plus())
      setMaxAtomicSizeInBitsSupported(64);
    else
      setMaxAtomicSizeInBitsSupported(32);
  } else if (Subtarget->hasLeonCasa())
    setMaxAtomicSizeInBitsSupported(32);
  else
    setMaxAtomicSizeInBitsSupported(0);

  setMinCmpXchgSizeInBits(32);

  setOperationAction(ISD::ATOMIC_SWAP, MVT::i32, Legal);

  setOperationAction(ISD::ATOMIC_FENCE, MVT::Other,
                     Subtarget->isLeon() ? Custom : Legal);

  // Custom Lower Atomic LOAD/STORE
  setOperationAction(ISD::ATOMIC_LOAD, MVT::i32, Custom);
  setOperationAction(ISD::ATOMIC_STORE, MVT::i32, Custom);
  setAtomicLoadExtAction({ISD::EXTLOAD, ISD::ZEXTLOAD, ISD::SEXTLOAD}, MVT::i32,
                         {MVT::i8, MVT::i16}, Custom);

  if (Subtarget->is64Bit()) {
    setOperationAction(ISD::ATOMIC_CMP_SWAP, MVT::i64, Legal);
    setOperationAction(ISD::ATOMIC_SWAP, MVT::i64, Legal);
    setOperationAction(ISD::ATOMIC_LOAD, MVT::i64, Custom);
    setOperationAction(ISD::ATOMIC_STORE, MVT::i64, Custom);
    setAtomicLoadExtAction({ISD::EXTLOAD, ISD::ZEXTLOAD, ISD::SEXTLOAD},
                           MVT::i64, {MVT::i8, MVT::i16, MVT::i32}, Custom);
  } else if (Subtarget->isV9() && Subtarget->isV8Plus()) {
    // As in GCC, 64-bit atomic loads and stores use ldd/std, and 64-bit
    // compare-and-swap uses casx on values packed into %g/%o registers.
    // Everything else is expanded to a compare-and-swap loop.
    setOperationAction(ISD::ATOMIC_CMP_SWAP, MVT::i64, Custom);
    setOperationAction(ISD::ATOMIC_LOAD, MVT::i64, Custom);
    setOperationAction(ISD::ATOMIC_STORE, MVT::i64, Custom);
  }

  if (!Subtarget->isV9()) {
    // SparcV8 does not have FNEGD and FABSD.
    setOperationAction(ISD::FNEG, MVT::f64, Custom);
    setOperationAction(ISD::FABS, MVT::f64, Custom);
  }

  setOperationAction(ISD::FSIN , MVT::f128, Expand);
  setOperationAction(ISD::FCOS , MVT::f128, Expand);
  setOperationAction(ISD::FSINCOS, MVT::f128, Expand);
  setOperationAction(ISD::FREM, MVT::f128, LibCall);
  setOperationAction(ISD::FMA  , MVT::f128, Expand);
  setOperationAction(ISD::FSIN , MVT::f64, Expand);
  setOperationAction(ISD::FCOS , MVT::f64, Expand);
  setOperationAction(ISD::FSINCOS, MVT::f64, Expand);
  setOperationAction(ISD::FREM, MVT::f64, LibCall);
  setOperationAction(ISD::FMA, MVT::f64,
                     Subtarget->isUA2007() ? Legal : Expand);
  setOperationAction(ISD::FSIN , MVT::f32, Expand);
  setOperationAction(ISD::FCOS , MVT::f32, Expand);
  setOperationAction(ISD::FSINCOS, MVT::f32, Expand);
  setOperationAction(ISD::FREM, MVT::f32, LibCall);
  setOperationAction(ISD::FMA, MVT::f32,
                     Subtarget->isUA2007() ? Legal : Expand);
  setOperationAction(ISD::ROTL , MVT::i32, Expand);
  setOperationAction(ISD::ROTR , MVT::i32, Expand);
  setOperationAction(ISD::BSWAP, MVT::i32, Subtarget->isV9() ? Custom : Expand);
  setOperationAction(ISD::FCOPYSIGN, MVT::f128, Expand);
  setOperationAction(ISD::FCOPYSIGN, MVT::f64, Expand);
  setOperationAction(ISD::FCOPYSIGN, MVT::f32, Expand);
  setOperationAction(ISD::FPOW , MVT::f128, Expand);
  setOperationAction(ISD::FPOW , MVT::f64, Expand);
  setOperationAction(ISD::FPOW , MVT::f32, Expand);

  setOperationAction(ISD::SHL_PARTS, MVT::i32, Expand);
  setOperationAction(ISD::SRA_PARTS, MVT::i32, Expand);
  setOperationAction(ISD::SRL_PARTS, MVT::i32, Expand);

  // Expands to [SU]MUL_LOHI.
  setOperationAction(ISD::MULHU,     MVT::i32, Expand);
  setOperationAction(ISD::MULHS,     MVT::i32, Expand);
  setOperationAction(ISD::MUL,       MVT::i32, Expand);

  // V7 has no multiply and divide instructions, but SPARClite and SPARClet
  // have the multiply ones.
  if (Subtarget->useSoftMulDiv() || !Subtarget->hasMul()) {
    // .umul works for both signed and unsigned
    setOperationAction(ISD::SMUL_LOHI, MVT::i32, Expand);
    setOperationAction(ISD::UMUL_LOHI, MVT::i32, Expand);
  }
  if (Subtarget->useSoftMulDiv() || !Subtarget->isV8()) {
    setOperationAction(ISD::SDIV, MVT::i32, Expand);
    setOperationAction(ISD::UDIV, MVT::i32, Expand);
  }

  if (Subtarget->is64Bit()) {
    setOperationAction(ISD::UMUL_LOHI, MVT::i64, Expand);
    setOperationAction(ISD::SMUL_LOHI, MVT::i64, Expand);
    setOperationAction(ISD::MULHU, MVT::i64,
                       Subtarget->isVIS3() ? Legal : Expand);
    setOperationAction(ISD::MULHS, MVT::i64,
                       Subtarget->isVIS3() ? Legal : Expand);

    // Without VIS3 there is no instruction for the high half of a 64 x 64
    // multiply. Expand overflow-checking and widening multiplies inline
    // instead of calling __multi3.
    if (!Subtarget->isVIS3()) {
      setOperationAction(ISD::UMULO, MVT::i64, Custom);
      setOperationAction(ISD::SMULO, MVT::i64, Custom);
      setOperationAction(ISD::MUL, MVT::i128, Custom);
    }

    setOperationAction(ISD::SHL_PARTS, MVT::i64, Expand);
    setOperationAction(ISD::SRA_PARTS, MVT::i64, Expand);
    setOperationAction(ISD::SRL_PARTS, MVT::i64, Expand);
  }

  // VASTART needs to be custom lowered to use the VarArgsFrameIndex.
  setOperationAction(ISD::VASTART           , MVT::Other, Custom);
  // VAARG needs to be lowered to not do unaligned accesses for doubles.
  setOperationAction(ISD::VAARG             , MVT::Other, Custom);

  setOperationAction(ISD::TRAP              , MVT::Other, Legal);
  setOperationAction(ISD::DEBUGTRAP         , MVT::Other, Legal);

  // Use the default implementation.
  setOperationAction(ISD::VACOPY            , MVT::Other, Expand);
  setOperationAction(ISD::VAEND             , MVT::Other, Expand);
  setOperationAction(ISD::STACKSAVE         , MVT::Other, Expand);
  setOperationAction(ISD::STACKRESTORE      , MVT::Other, Expand);
  setOperationAction(ISD::DYNAMIC_STACKALLOC, MVT::i32  , Custom);
  setOperationAction(ISD::STACKADDRESS, MVT::Other, Custom);

  setStackPointerRegisterToSaveRestore(SP::O6);

  setOperationAction(ISD::CTPOP, MVT::i32,
                     Subtarget->usePopc() ? Legal : Expand);

  if (Subtarget->isV9() && Subtarget->hasHardQuad()) {
    setOperationAction(ISD::LOAD, MVT::f128, Legal);
    setOperationAction(ISD::STORE, MVT::f128, Legal);
  } else {
    setOperationAction(ISD::LOAD, MVT::f128, Custom);
    setOperationAction(ISD::STORE, MVT::f128, Custom);
  }

  if (Subtarget->hasHardQuad()) {
    setOperationAction(ISD::FADD,  MVT::f128, Legal);
    setOperationAction(ISD::FSUB,  MVT::f128, Legal);
    setOperationAction(ISD::FMUL,  MVT::f128, Legal);
    setOperationAction(ISD::FDIV,  MVT::f128, Legal);
    setOperationAction(ISD::FSQRT, MVT::f128, Legal);
    setOperationAction(ISD::FP_EXTEND, MVT::f128, Legal);
    setOperationAction(ISD::FP_ROUND,  MVT::f64, Legal);
    if (Subtarget->isV9()) {
      setOperationAction(ISD::FNEG, MVT::f128, Legal);
      setOperationAction(ISD::FABS, MVT::f128, Legal);
    } else {
      setOperationAction(ISD::FNEG, MVT::f128, Custom);
      setOperationAction(ISD::FABS, MVT::f128, Custom);
    }
  } else {
    // Custom legalize f128 operations.

    setOperationAction(ISD::FADD,  MVT::f128, Custom);
    setOperationAction(ISD::FSUB,  MVT::f128, Custom);
    setOperationAction(ISD::FMUL,  MVT::f128, Custom);
    setOperationAction(ISD::FDIV,  MVT::f128, Custom);
    setOperationAction(ISD::FSQRT, MVT::f128, Custom);
    setOperationAction(ISD::FNEG,  MVT::f128, Custom);
    setOperationAction(ISD::FABS,  MVT::f128, Custom);

    setOperationAction(ISD::FP_EXTEND, MVT::f128, Custom);
    setOperationAction(ISD::FP_ROUND,  MVT::f64, Custom);
    setOperationAction(ISD::FP_ROUND, MVT::f32, Custom);
  }

  if (Subtarget->hasNoFMULS()) {
    setOperationAction(ISD::FMUL, MVT::f32, Promote);
  }

  // Constrained (strict) floating-point support. With soft-float all FP
  // operations become libcalls during type legalization instead.
  IsStrictFPEnabled = true;
  if (!Subtarget->useSoftFloat()) {
    for (MVT VT : {MVT::f32, MVT::f64}) {
      setOperationAction({ISD::STRICT_FADD, ISD::STRICT_FSUB, ISD::STRICT_FMUL,
                          ISD::STRICT_FDIV, ISD::STRICT_FSQRT},
                         VT, Legal);
      setOperationAction(ISD::STRICT_FMA, VT,
                         Subtarget->isUA2007() ? Legal : Expand);
    }
    setOperationAction(ISD::STRICT_FP_EXTEND, MVT::f64, Legal);
    setOperationAction(ISD::STRICT_FP_ROUND, MVT::f32, Legal);

    for (MVT VT : {MVT::f32, MVT::f64, MVT::f128})
      setOperationAction({ISD::STRICT_FSETCC, ISD::STRICT_FSETCCS}, VT, Custom);

    for (MVT VT : {MVT::i32, MVT::i64})
      setOperationAction({ISD::STRICT_FP_TO_SINT, ISD::STRICT_FP_TO_UINT,
                          ISD::STRICT_SINT_TO_FP, ISD::STRICT_UINT_TO_FP},
                         VT, Custom);

    if (Subtarget->hasHardQuad()) {
      setOperationAction({ISD::STRICT_FADD, ISD::STRICT_FSUB, ISD::STRICT_FMUL,
                          ISD::STRICT_FDIV, ISD::STRICT_FSQRT,
                          ISD::STRICT_FP_EXTEND},
                         MVT::f128, Legal);
      setOperationAction(ISD::STRICT_FP_ROUND, MVT::f64, Legal);
    } else {
      setOperationAction({ISD::STRICT_FADD, ISD::STRICT_FSUB, ISD::STRICT_FMUL,
                          ISD::STRICT_FDIV, ISD::STRICT_FSQRT,
                          ISD::STRICT_FP_EXTEND},
                         MVT::f128, Custom);
      setOperationAction(ISD::STRICT_FP_ROUND, MVT::f64, Custom);
      setOperationAction(ISD::STRICT_FP_ROUND, MVT::f32, Custom);
    }

    if (Subtarget->hasNoFMULS())
      setOperationAction(ISD::STRICT_FMUL, MVT::f32, Promote);
  }

  // Custom combine bitcast between f64 and v2i32
  if (!Subtarget->is64Bit())
    setTargetDAGCombine(ISD::BITCAST);

  if (Subtarget->isV9())
    setTargetDAGCombine({ISD::BSWAP, ISD::STORE});

  if (!Subtarget->is64Bit() && Subtarget->useSoftFloat())
    setTargetDAGCombine({ISD::SETCC, ISD::SELECT_CC, ISD::BR_CC,
                         ISD::STRICT_FSETCC, ISD::STRICT_FSETCCS});

  if (Subtarget->hasLeonCycleCounter())
    setOperationAction({ISD::READCYCLECOUNTER, ISD::READSTEADYCOUNTER},
                       MVT::i64, Custom);

  if (Subtarget->isVIS3()) {
    setOperationAction(ISD::CTLZ, MVT::i32, Legal);
    setOperationAction(ISD::CTLZ, MVT::i64, Legal);
    setOperationAction(ISD::CTLZ_ZERO_POISON, MVT::i32, Legal);
    setOperationAction(ISD::CTLZ_ZERO_POISON, MVT::i64, Legal);

    setOperationAction(ISD::CTTZ, MVT::i32,
                       Subtarget->is64Bit() ? Promote : Expand);
    setOperationAction(ISD::CTTZ, MVT::i64, Expand);
    setOperationAction(ISD::CTTZ_ZERO_POISON, MVT::i32,
                       Subtarget->is64Bit() ? Promote : Expand);
    setOperationAction(ISD::CTTZ_ZERO_POISON, MVT::i64, Expand);
  } else if (Subtarget->usePopc()) {
    setOperationAction(ISD::CTLZ, MVT::i32, Expand);
    setOperationAction(ISD::CTLZ, MVT::i64, Expand);
    setOperationAction(ISD::CTLZ_ZERO_POISON, MVT::i32, Expand);
    setOperationAction(ISD::CTLZ_ZERO_POISON, MVT::i64, Expand);

    setOperationAction(ISD::CTTZ, MVT::i32, Expand);
    setOperationAction(ISD::CTTZ, MVT::i64, Expand);
    setOperationAction(ISD::CTTZ_ZERO_POISON, MVT::i32, Expand);
    setOperationAction(ISD::CTTZ_ZERO_POISON, MVT::i64, Expand);
  } else {
    setOperationAction(ISD::CTLZ, MVT::i32, Expand);
    setOperationAction(ISD::CTLZ, MVT::i64, Expand);
    setOperationAction(ISD::CTLZ_ZERO_POISON, MVT::i32,
                       Subtarget->is64Bit() ? Promote : LibCall);
    setOperationAction(ISD::CTLZ_ZERO_POISON, MVT::i64, LibCall);

    // FIXME here we don't have any ISA extensions that could help us, so to
    // prevent large expansions those should be made into LibCalls.
    setOperationAction(ISD::CTTZ, MVT::i32, Expand);
    setOperationAction(ISD::CTTZ, MVT::i64, Expand);
    setOperationAction(ISD::CTTZ_ZERO_POISON, MVT::i32, Expand);
    setOperationAction(ISD::CTTZ_ZERO_POISON, MVT::i64, Expand);
  }

  setOperationAction(ISD::INTRINSIC_WO_CHAIN, MVT::Other, Custom);

  // Some processors have no branch predictor and have pipelines longer than
  // what can be covered by the delay slot. This results in a stall, so mark
  // branches to be expensive on those processors.
  setJumpIsExpensive(Subtarget->hasNoPredictor());
  // The high cost of branching means that using conditional moves will
  // still be profitable even if the condition is predictable.
  PredictableSelectIsExpensive = !isJumpExpensive();

  setMinFunctionAlignment(Align(4));

  computeRegisterProperties(Subtarget->getRegisterInfo());
}

bool SparcTargetLowering::useSoftFloat() const {
  return Subtarget->useSoftFloat();
}

// Integer vectors are passed and returned like floating-point values of the
// same size, as per the Sun VIS SDK and as GCC does, whether or not VIS is
// enabled: a vector of up to 4 bytes like a float, in the low bits, and an
// 8-byte vector like a double.
// On 64-bit SPARC a 16-byte vector is passed like two doubles. Larger vectors,
// and vectors larger than 8 bytes on 32-bit SPARC, are passed by reference,
// which the frontend takes care of. With soft-float the values go in integer
// registers instead, like floats and doubles do.
//
// Return the register type to use for VT and set NumRegs, or return
// INVALID_SIMPLE_VALUE_TYPE if VT is not such a vector.
static MVT getIntVectorRegisterVT(const SparcSubtarget &Subtarget, EVT VT,
                                  unsigned &NumRegs) {
  if (!VT.isFixedLengthVector() || !VT.isInteger())
    return MVT::INVALID_SIMPLE_VALUE_TYPE;

  unsigned EltSize = VT.getScalarSizeInBits();
  if (EltSize < 8 || EltSize > 64 || !isPowerOf2_32(EltSize))
    return MVT::INVALID_SIMPLE_VALUE_TYPE;

  bool SoftFloat = Subtarget.useSoftFloat();
  switch (VT.getFixedSizeInBits()) {
  case 8:
  case 16:
  case 32:
    NumRegs = 1;
    return SoftFloat ? MVT::i32 : MVT::f32;
  case 64:
    NumRegs = 1;
    if (SoftFloat)
      return Subtarget.is64Bit() ? MVT::i64 : MVT::v2i32;
    return MVT::f64;
  case 128:
    if (!Subtarget.is64Bit())
      break;
    NumRegs = 2;
    return SoftFloat ? MVT::i64 : MVT::f64;
  }
  return MVT::INVALID_SIMPLE_VALUE_TYPE;
}

MVT SparcTargetLowering::getRegisterTypeForCallingConv(LLVMContext &Context,
                                                       CallingConv::ID CC,
                                                       EVT VT) const {
  unsigned NumRegs;
  MVT RegisterVT = getIntVectorRegisterVT(*Subtarget, VT, NumRegs);
  if (RegisterVT.isValid())
    return RegisterVT;
  return TargetLowering::getRegisterTypeForCallingConv(Context, CC, VT);
}

unsigned SparcTargetLowering::getNumRegistersForCallingConv(
    LLVMContext &Context, CallingConv::ID CC, EVT VT) const {
  unsigned NumRegs;
  if (getIntVectorRegisterVT(*Subtarget, VT, NumRegs).isValid())
    return NumRegs;
  return TargetLowering::getNumRegistersForCallingConv(Context, CC, VT);
}

unsigned SparcTargetLowering::getVectorTypeBreakdownForCallingConv(
    LLVMContext &Context, CallingConv::ID CC, EVT VT, EVT &IntermediateVT,
    unsigned &NumIntermediates, MVT &RegisterVT) const {
  unsigned NumRegs;
  MVT RegVT = getIntVectorRegisterVT(*Subtarget, VT, NumRegs);
  if (!RegVT.isValid())
    return TargetLowering::getVectorTypeBreakdownForCallingConv(
        Context, CC, VT, IntermediateVT, NumIntermediates, RegisterVT);

  RegisterVT = RegVT;
  NumIntermediates = NumRegs;
  IntermediateVT = NumRegs == 1 ? VT : VT.getHalfNumVectorElementsVT(Context);
  return NumRegs;
}

EVT SparcTargetLowering::getSetCCResultType(const DataLayout &, LLVMContext &,
                                            EVT VT) const {
  if (!VT.isVector())
    return MVT::i32;
  return VT.changeVectorElementTypeToInteger();
}

/// isMaskedValueZeroForTargetNode - Return true if 'Op & Mask' is known to
/// be zero. Op is expected to be a target specific node. Used by DAG
/// combiner.
void SparcTargetLowering::computeKnownBitsForTargetNode
                                (const SDValue Op,
                                 KnownBits &Known,
                                 const APInt &DemandedElts,
                                 const SelectionDAG &DAG,
                                 unsigned Depth) const {
  KnownBits Known2;
  Known.resetAll();

  switch (Op.getOpcode()) {
  default: break;
  case SPISD::SELECT_ICC:
  case SPISD::SELECT_XCC:
  case SPISD::SELECT_FCC:
    Known = DAG.computeKnownBits(Op.getOperand(1), Depth + 1);
    Known2 = DAG.computeKnownBits(Op.getOperand(0), Depth + 1);

    // Only known if known in both the LHS and RHS.
    Known = Known.intersectWith(Known2);
    break;
  }
}

// Look at LHS/RHS/CC and see if they are a lowered setcc instruction.  If so
// set LHS/RHS and SPCC to the LHS/RHS of the setcc and SPCC to the condition.
static void LookThroughSetCC(SDValue &LHS, SDValue &RHS,
                             ISD::CondCode CC, unsigned &SPCC) {
  if (isNullConstant(RHS) && CC == ISD::SETNE &&
      (((LHS.getOpcode() == SPISD::SELECT_ICC ||
         LHS.getOpcode() == SPISD::SELECT_XCC) &&
        LHS.getOperand(3).getOpcode() == SPISD::CMPICC) ||
       (LHS.getOpcode() == SPISD::SELECT_FCC &&
        (LHS.getOperand(3).getOpcode() == SPISD::CMPFCC ||
         LHS.getOperand(3).getOpcode() == SPISD::CMPFCC_V9))) &&
      isOneConstant(LHS.getOperand(0)) && isNullConstant(LHS.getOperand(1))) {
    SDValue CMPCC = LHS.getOperand(3);
    SPCC = LHS.getConstantOperandVal(2);
    LHS = CMPCC.getOperand(0);
    RHS = CMPCC.getOperand(1);
  }
}

// Convert to a target node and set target flags.
SDValue SparcTargetLowering::withTargetFlags(SDValue Op, unsigned TF,
                                             SelectionDAG &DAG) const {
  if (const GlobalAddressSDNode *GA = dyn_cast<GlobalAddressSDNode>(Op))
    return DAG.getTargetGlobalAddress(GA->getGlobal(),
                                      SDLoc(GA),
                                      GA->getValueType(0),
                                      GA->getOffset(), TF);

  if (const ConstantPoolSDNode *CP = dyn_cast<ConstantPoolSDNode>(Op))
    return DAG.getTargetConstantPool(CP->getConstVal(), CP->getValueType(0),
                                     CP->getAlign(), CP->getOffset(), TF);

  if (const BlockAddressSDNode *BA = dyn_cast<BlockAddressSDNode>(Op))
    return DAG.getTargetBlockAddress(BA->getBlockAddress(),
                                     Op.getValueType(),
                                     0,
                                     TF);

  if (const JumpTableSDNode *JT = dyn_cast<JumpTableSDNode>(Op))
    return DAG.getTargetJumpTable(JT->getIndex(), Op.getValueType(), TF);

  if (const ExternalSymbolSDNode *ES = dyn_cast<ExternalSymbolSDNode>(Op))
    return DAG.getTargetExternalSymbol(ES->getSymbol(),
                                       ES->getValueType(0), TF);

  llvm_unreachable("Unhandled address SDNode");
}

// Split Op into high and low parts according to HiTF and LoTF.
// Return an ADD node combining the parts.
SDValue SparcTargetLowering::makeHiLoPair(SDValue Op,
                                          unsigned HiTF, unsigned LoTF,
                                          SelectionDAG &DAG) const {
  SDLoc DL(Op);
  EVT VT = Op.getValueType();
  SDValue Hi = DAG.getNode(SPISD::Hi, DL, VT, withTargetFlags(Op, HiTF, DAG));
  SDValue Lo = DAG.getNode(SPISD::Lo, DL, VT, withTargetFlags(Op, LoTF, DAG));
  return DAG.getNode(ISD::ADD, DL, VT, Hi, Lo);
}

// Build SDNodes for producing an address from a GlobalAddress, ConstantPool,
// or ExternalSymbol SDNode.
SDValue SparcTargetLowering::makeAddress(SDValue Op, SelectionDAG &DAG) const {
  SDLoc DL(Op);
  EVT VT = getPointerTy(DAG.getDataLayout());

  // Handle PIC mode first.
  if (isPositionIndependent()) {
    const Module *M = DAG.getMachineFunction().getFunction().getParent();
    PICLevel::Level picLevel = M->getPICLevel();

    SDValue GlobalBase = DAG.getNode(SPISD::GLOBAL_BASE_REG, DL, VT);
    // GLOBAL_BASE_REG codegen'ed with call. Inform MFI that this
    // function has calls.
    MachineFrameInfo &MFI = DAG.getMachineFunction().getFrameInfo();
    MFI.setHasCalls(true);

    if (picLevel == PICLevel::SmallPIC) {
      // This is the pic13 code model, the GOT is known to be smaller than 8KiB.
      // There is no 13-bit form of the GOTDATA_OP relocations, so always load
      // the address from the GOT.
      SDValue Idx = DAG.getNode(SPISD::Lo, DL, Op.getValueType(),
                                withTargetFlags(Op, ELF::R_SPARC_GOT13, DAG));
      SDValue AbsAddr = DAG.getNode(ISD::ADD, DL, VT, GlobalBase, Idx);
      return DAG.getLoad(VT, DL, DAG.getEntryNode(), AbsAddr,
                         MachinePointerInfo::getGOT(DAG.getMachineFunction()));
    }

    // This is the pic32 code model, the GOT is known to be smaller than 4GB.
    // Use the GOTDATA_OP sequence:
    //
    //   sethi %gdop_hix22(sym), %r1
    //   xor   %r1, %gdop_lox10(sym), %r1
    //   ld[x] [%gotbase + %r1], %r2, %gdop(sym)
    //
    // The three relocations tell the linker this is a GOT load of sym's
    // address. If sym binds locally, the linker rewrites the sethi/xor to
    // produce sym's offset from the GOT and turns the load into an add, so
    // nothing is read from the GOT at run time. This matches GCC and matters
    // for code that runs before dynamic relocations are applied, such as the
    // dynamic linker's own startup code.
    SDValue Hi =
        DAG.getNode(SPISD::Hi, DL, VT,
                    withTargetFlags(Op, ELF::R_SPARC_GOTDATA_OP_HIX22, DAG));
    SDValue Lo =
        DAG.getNode(SPISD::Lo, DL, VT,
                    withTargetFlags(Op, ELF::R_SPARC_GOTDATA_OP_LOX10, DAG));
    SDValue Idx = DAG.getNode(ISD::XOR, DL, VT, Hi, Lo);
    SDValue AbsAddr = DAG.getNode(ISD::ADD, DL, VT, GlobalBase, Idx);
    // Attach a GOT memory operand, as for the plain GOT load above, so that
    // the load is still known to be invariant and can be hoisted, CSE'd and
    // rematerialized.
    SDValue Ops[] = {DAG.getEntryNode(), AbsAddr,
                     withTargetFlags(Op, ELF::R_SPARC_GOTDATA_OP, DAG)};
    return DAG.getMemIntrinsicNode(
        SPISD::LOAD_GDOP, DL, DAG.getVTList(VT, MVT::Other), Ops, VT,
        MachinePointerInfo::getGOT(DAG.getMachineFunction()),
        /*Alignment=*/std::nullopt, MachineMemOperand::MOLoad);
  }

  // This is one of the absolute code models.
  switch(getTargetMachine().getCodeModel()) {
  default:
    llvm_unreachable("Unsupported absolute code model");
  case CodeModel::Small:
    // abs32.
    return makeHiLoPair(Op, ELF::R_SPARC_HI22, ELF::R_SPARC_LO10, DAG);
  case CodeModel::Medium: {
    // abs44.
    SDValue H44 = makeHiLoPair(Op, ELF::R_SPARC_H44, ELF::R_SPARC_M44, DAG);
    H44 = DAG.getNode(ISD::SHL, DL, VT, H44, DAG.getConstant(12, DL, MVT::i32));
    SDValue L44 = withTargetFlags(Op, ELF::R_SPARC_L44, DAG);
    L44 = DAG.getNode(SPISD::Lo, DL, VT, L44);
    return DAG.getNode(ISD::ADD, DL, VT, H44, L44);
  }
  case CodeModel::Large: {
    // abs64.
    SDValue Hi = makeHiLoPair(Op, ELF::R_SPARC_HH22, ELF::R_SPARC_HM10, DAG);
    Hi = DAG.getNode(ISD::SHL, DL, VT, Hi, DAG.getConstant(32, DL, MVT::i32));
    // As in GCC, use %lm for the low 32 bits. %hi would fail to link for an
    // address above 4 GiB, as R_SPARC_HI22 checks that it fits in 32 bits.
    SDValue Lo = makeHiLoPair(Op, ELF::R_SPARC_LM22, ELF::R_SPARC_LO10, DAG);
    return DAG.getNode(ISD::ADD, DL, VT, Hi, Lo);
  }
  }
}

SDValue SparcTargetLowering::LowerGlobalAddress(SDValue Op,
                                                SelectionDAG &DAG) const {
  return makeAddress(Op, DAG);
}

SDValue SparcTargetLowering::LowerConstantPool(SDValue Op,
                                               SelectionDAG &DAG) const {
  return makeAddress(Op, DAG);
}

SDValue SparcTargetLowering::LowerBlockAddress(SDValue Op,
                                               SelectionDAG &DAG) const {
  return makeAddress(Op, DAG);
}

SDValue SparcTargetLowering::LowerGlobalTLSAddress(SDValue Op,
                                                   SelectionDAG &DAG) const {

  GlobalAddressSDNode *GA = cast<GlobalAddressSDNode>(Op);
  if (DAG.getTarget().useEmulatedTLS())
    return LowerToTLSEmulatedModel(GA, DAG);

  SDLoc DL(GA);
  const GlobalValue *GV = GA->getGlobal();
  EVT PtrVT = getPointerTy(DAG.getDataLayout());

  TLSModel::Model model = getTargetMachine().getTLSModel(GV);

  if (model == TLSModel::GeneralDynamic || model == TLSModel::LocalDynamic) {
    unsigned HiTF =
        ((model == TLSModel::GeneralDynamic) ? ELF::R_SPARC_TLS_GD_HI22
                                             : ELF::R_SPARC_TLS_LDM_HI22);
    unsigned LoTF =
        ((model == TLSModel::GeneralDynamic) ? ELF::R_SPARC_TLS_GD_LO10
                                             : ELF::R_SPARC_TLS_LDM_LO10);
    unsigned addTF =
        ((model == TLSModel::GeneralDynamic) ? ELF::R_SPARC_TLS_GD_ADD
                                             : ELF::R_SPARC_TLS_LDM_ADD);
    unsigned callTF =
        ((model == TLSModel::GeneralDynamic) ? ELF::R_SPARC_TLS_GD_CALL
                                             : ELF::R_SPARC_TLS_LDM_CALL);

    SDValue HiLo = makeHiLoPair(Op, HiTF, LoTF, DAG);
    SDValue Base = DAG.getNode(SPISD::GLOBAL_BASE_REG, DL, PtrVT);
    SDValue Argument = DAG.getNode(SPISD::TLS_ADD, DL, PtrVT, Base, HiLo,
                               withTargetFlags(Op, addTF, DAG));

    SDValue Chain = DAG.getEntryNode();
    SDValue InGlue;

    Chain = DAG.getCALLSEQ_START(Chain, 0, 0, DL);
    Chain = DAG.getCopyToReg(Chain, DL, SP::O0, Argument, InGlue);
    InGlue = Chain.getValue(1);
    SDValue Callee = DAG.getTargetExternalSymbol("__tls_get_addr", PtrVT);
    SDValue Symbol = withTargetFlags(Op, callTF, DAG);

    SDVTList NodeTys = DAG.getVTList(MVT::Other, MVT::Glue);
    const uint32_t *Mask = Subtarget->getRegisterInfo()->getCallPreservedMask(
        DAG.getMachineFunction(), CallingConv::C);
    assert(Mask && "Missing call preserved mask for calling convention");
    SDValue Ops[] = {Chain,
                     Callee,
                     Symbol,
                     DAG.getRegister(SP::O0, PtrVT),
                     DAG.getRegisterMask(Mask),
                     InGlue};
    Chain = DAG.getNode(SPISD::TLS_CALL, DL, NodeTys, Ops);
    InGlue = Chain.getValue(1);
    Chain = DAG.getCALLSEQ_END(Chain, 0, 0, InGlue, DL);
    InGlue = Chain.getValue(1);
    SDValue Ret = DAG.getCopyFromReg(Chain, DL, SP::O0, PtrVT, InGlue);

    if (model != TLSModel::LocalDynamic)
      return Ret;

    SDValue Hi =
        DAG.getNode(SPISD::Hi, DL, PtrVT,
                    withTargetFlags(Op, ELF::R_SPARC_TLS_LDO_HIX22, DAG));
    SDValue Lo =
        DAG.getNode(SPISD::Lo, DL, PtrVT,
                    withTargetFlags(Op, ELF::R_SPARC_TLS_LDO_LOX10, DAG));
    HiLo =  DAG.getNode(ISD::XOR, DL, PtrVT, Hi, Lo);
    return DAG.getNode(SPISD::TLS_ADD, DL, PtrVT, Ret, HiLo,
                       withTargetFlags(Op, ELF::R_SPARC_TLS_LDO_ADD, DAG));
  }

  if (model == TLSModel::InitialExec) {
    unsigned ldTF = ((PtrVT == MVT::i64) ? ELF::R_SPARC_TLS_IE_LDX
                                         : ELF::R_SPARC_TLS_IE_LD);

    SDValue Base = DAG.getNode(SPISD::GLOBAL_BASE_REG, DL, PtrVT);

    // GLOBAL_BASE_REG codegen'ed with call. Inform MFI that this
    // function has calls.
    MachineFrameInfo &MFI = DAG.getMachineFunction().getFrameInfo();
    MFI.setHasCalls(true);

    SDValue TGA = makeHiLoPair(Op, ELF::R_SPARC_TLS_IE_HI22,
                               ELF::R_SPARC_TLS_IE_LO10, DAG);
    SDValue Ptr = DAG.getNode(ISD::ADD, DL, PtrVT, Base, TGA);
    SDValue Ops[] = {DAG.getEntryNode(), Ptr, withTargetFlags(Op, ldTF, DAG)};
    SDValue Offset = DAG.getMemIntrinsicNode(
        SPISD::TLS_LD, DL, DAG.getVTList(PtrVT, MVT::Other), Ops, PtrVT,
        MachinePointerInfo::getGOT(DAG.getMachineFunction()),
        /*Alignment=*/std::nullopt, MachineMemOperand::MOLoad);
    return DAG.getNode(SPISD::TLS_ADD, DL, PtrVT,
                       DAG.getRegister(SP::G7, PtrVT), Offset,
                       withTargetFlags(Op, ELF::R_SPARC_TLS_IE_ADD, DAG));
  }

  assert(model == TLSModel::LocalExec);
  SDValue Hi = DAG.getNode(SPISD::Hi, DL, PtrVT,
                           withTargetFlags(Op, ELF::R_SPARC_TLS_LE_HIX22, DAG));
  SDValue Lo = DAG.getNode(SPISD::Lo, DL, PtrVT,
                           withTargetFlags(Op, ELF::R_SPARC_TLS_LE_LOX10, DAG));
  SDValue Offset =  DAG.getNode(ISD::XOR, DL, PtrVT, Hi, Lo);

  return DAG.getNode(ISD::ADD, DL, PtrVT,
                     DAG.getRegister(SP::G7, PtrVT), Offset);
}

SDValue SparcTargetLowering::LowerF128_LibCallArg(SDValue Chain,
                                                  ArgListTy &Args, SDValue Arg,
                                                  const SDLoc &DL,
                                                  SelectionDAG &DAG) const {
  MachineFrameInfo &MFI = DAG.getMachineFunction().getFrameInfo();
  EVT ArgVT = Arg.getValueType();
  Type *ArgTy = ArgVT.getTypeForEVT(*DAG.getContext());

  if (ArgTy->isFP128Ty()) {
    // Create a stack object and pass the pointer to the library function.
    int FI = MFI.CreateStackObject(16, Align(8), false);
    SDValue FIPtr = DAG.getFrameIndex(FI, getPointerTy(DAG.getDataLayout()));
    Chain = DAG.getStore(Chain, DL, Arg, FIPtr, MachinePointerInfo(), Align(8));
    Args.emplace_back(FIPtr, PointerType::getUnqual(ArgTy->getContext()));
  } else {
    Args.emplace_back(Arg, ArgTy);
  }
  return Chain;
}

SDValue SparcTargetLowering::LowerF128Op(SDValue Op, SelectionDAG &DAG,
                                         RTLIB::Libcall LibFunc,
                                         unsigned numArgs) const {
  RTLIB::LibcallImpl LibFuncImpl = DAG.getLibcalls().getLibcallImpl(LibFunc);
  if (LibFuncImpl == RTLIB::Unsupported)
    return SDValue();

  ArgListTy Args;

  MachineFrameInfo &MFI = DAG.getMachineFunction().getFrameInfo();
  auto PtrVT = getPointerTy(DAG.getDataLayout());

  SDValue Callee = DAG.getExternalSymbol(LibFuncImpl, PtrVT);
  Type *RetTy = Op.getValueType().getTypeForEVT(*DAG.getContext());
  Type *RetTyABI = RetTy;
  // Constrained operations carry their chain as operand 0 and must produce
  // an output chain, so the libcall is ordered with respect to other
  // FP-environment accesses.
  bool IsStrict = Op->isStrictFPOpcode();
  SDValue Chain = IsStrict ? Op.getOperand(0) : DAG.getEntryNode();
  unsigned FirstArg = IsStrict ? 1 : 0;
  SDLoc DL(Op);
  SDValue RetPtr;

  if (RetTy->isFP128Ty()) {
    // Create a Stack Object to receive the return value of type f128.
    int RetFI = MFI.CreateStackObject(16, Align(8), false);
    RetPtr = DAG.getFrameIndex(RetFI, PtrVT);
    ArgListEntry Entry(RetPtr, PointerType::getUnqual(RetTy->getContext()));
    if (!Subtarget->is64Bit()) {
      Entry.IsSRet = true;
      Entry.IndirectType = RetTy;
    }
    Entry.IsReturned = false;
    Args.push_back(Entry);
    RetTyABI = Type::getVoidTy(*DAG.getContext());
  }

  assert(Op->getNumOperands() >= numArgs + FirstArg && "Not enough operands!");
  for (unsigned i = 0, e = numArgs; i != e; ++i) {
    Chain =
        LowerF128_LibCallArg(Chain, Args, Op.getOperand(i + FirstArg), DL, DAG);
  }

  CallingConv::ID CC = DAG.getLibcalls().getLibcallImplCallingConv(LibFuncImpl);
  TargetLowering::CallLoweringInfo CLI(DAG);
  CLI.setDebugLoc(DL).setChain(Chain).setCallee(CC, RetTyABI, Callee,
                                                std::move(Args));

  std::pair<SDValue, SDValue> CallInfo = LowerCallTo(CLI);

  // chain is in second result.
  if (RetTyABI == RetTy) {
    if (IsStrict)
      return DAG.getMergeValues({CallInfo.first, CallInfo.second}, DL);
    return CallInfo.first;
  }

  assert (RetTy->isFP128Ty() && "Unexpected return type!");

  Chain = CallInfo.second;

  // Load RetPtr to get the return value.
  SDValue Result = DAG.getLoad(Op.getValueType(), DL, Chain, RetPtr,
                               MachinePointerInfo(), Align(8));
  if (IsStrict)
    return DAG.getMergeValues({Result, Result.getValue(1)}, DL);
  return Result;
}

// Return the f128 compare helper for SPCC, or nullptr if there is none. This
// is the same choice GCC makes: _Q_feq, _Q_fne, _Q_flt, _Q_fle, _Q_fgt and
// _Q_fge (or their _Qp_ forms) for the predicates they implement. An ult, ule,
// ugt or uge, as produced by inverting a branch, is the inverse of an oge, ogt,
// ole or olt, so it uses that helper with Invert set. Signaling is set to the
// helper's exception behaviour: _Q_feq and _Q_fne are quiet like fcmp, and the
// ordered relational helpers are signaling like fcmpe.
static const char *getF128PredicateLibCall(unsigned SPCC, bool Is64Bit,
                                           bool &Invert, bool &Signaling) {
  Invert = false;
  Signaling = true;
  switch (SPCC) {
  case SPCC::FCC_E:
    Signaling = false;
    return Is64Bit ? "_Qp_feq" : "_Q_feq";
  case SPCC::FCC_NE:
    Signaling = false;
    return Is64Bit ? "_Qp_fne" : "_Q_fne";
  case SPCC::FCC_UGE:
    Invert = true;
    [[fallthrough]];
  case SPCC::FCC_L:
    return Is64Bit ? "_Qp_flt" : "_Q_flt";
  case SPCC::FCC_UG:
    Invert = true;
    [[fallthrough]];
  case SPCC::FCC_LE:
    return Is64Bit ? "_Qp_fle" : "_Q_fle";
  case SPCC::FCC_ULE:
    Invert = true;
    [[fallthrough]];
  case SPCC::FCC_G:
    return Is64Bit ? "_Qp_fgt" : "_Q_fgt";
  case SPCC::FCC_UL:
    Invert = true;
    [[fallthrough]];
  case SPCC::FCC_GE:
    return Is64Bit ? "_Qp_fge" : "_Q_fge";
  default:
    return nullptr;
  }
}

SDValue SparcTargetLowering::LowerF128Compare(SDValue LHS, SDValue RHS,
                                              unsigned &SPCC, const SDLoc &DL,
                                              SelectionDAG &DAG) const {

  bool is64Bit = Subtarget->is64Bit();
  bool Invert, Signaling;
  const char *LibCall =
      getF128PredicateLibCall(SPCC, is64Bit, Invert, Signaling);
  bool IsPredicateCall = LibCall != nullptr;
  if (!IsPredicateCall)
    LibCall = is64Bit ? "_Qp_cmp" : "_Q_cmp";

  auto PtrVT = getPointerTy(DAG.getDataLayout());
  SDValue Callee = DAG.getExternalSymbol(LibCall, PtrVT);
  Type *RetTy = Type::getInt32Ty(*DAG.getContext());
  ArgListTy Args;
  SDValue Chain = DAG.getEntryNode();
  Chain = LowerF128_LibCallArg(Chain, Args, LHS, DL, DAG);
  Chain = LowerF128_LibCallArg(Chain, Args, RHS, DL, DAG);

  TargetLowering::CallLoweringInfo CLI(DAG);
  CLI.setDebugLoc(DL).setChain(Chain)
    .setCallee(CallingConv::C, RetTy, Callee, std::move(Args));

  std::pair<SDValue, SDValue> CallInfo = LowerCallTo(CLI);

  // result is in first, and chain is in second result.
  SDValue Result =  CallInfo.first;

  // The predicate helpers return nonzero if the predicate holds.
  if (IsPredicateCall) {
    SDValue RHS = DAG.getConstant(0, DL, Result.getValueType());
    SPCC = Invert ? SPCC::ICC_E : SPCC::ICC_NE;
    return DAG.getNode(SPISD::CMPICC, DL, MVT::Glue, Result, RHS);
  }

  switch (SPCC) {
  default:
    llvm_unreachable("Unhandled conditional code!");
  case SPCC::FCC_U  :  {
    SDValue RHS = DAG.getConstant(3, DL, Result.getValueType());
    SPCC = SPCC::ICC_E;
    return DAG.getNode(SPISD::CMPICC, DL, MVT::Glue, Result, RHS);
  }
  case SPCC::FCC_O  :  {
    SDValue RHS = DAG.getConstant(3, DL, Result.getValueType());
    SPCC = SPCC::ICC_NE;
    return DAG.getNode(SPISD::CMPICC, DL, MVT::Glue, Result, RHS);
  }
  case SPCC::FCC_LG :  {
    SDValue One = DAG.getConstant(1, DL, Result.getValueType());
    SDValue Two = DAG.getConstant(2, DL, Result.getValueType());
    Result = DAG.getNode(ISD::ADD, DL, Result.getValueType(), Result, One);
    Result = DAG.getNode(ISD::AND, DL, Result.getValueType(), Result, Two);
    SDValue RHS    = DAG.getConstant(0, DL, Result.getValueType());
    SPCC = SPCC::ICC_NE;
    return DAG.getNode(SPISD::CMPICC, DL, MVT::Glue, Result, RHS);
  }
  case SPCC::FCC_UE : {
    SDValue One = DAG.getConstant(1, DL, Result.getValueType());
    SDValue Two = DAG.getConstant(2, DL, Result.getValueType());
    Result = DAG.getNode(ISD::ADD, DL, Result.getValueType(), Result, One);
    Result = DAG.getNode(ISD::AND, DL, Result.getValueType(), Result, Two);
    SDValue RHS    = DAG.getConstant(0, DL, Result.getValueType());
    SPCC = SPCC::ICC_E;
    return DAG.getNode(SPISD::CMPICC, DL, MVT::Glue, Result, RHS);
  }
  }
}

// Lower a constrained f128 compare to a libcall. Use the predicate-specific
// helper when its exception behaviour matches, as GCC does. Otherwise call
// _Q_cmp/_Qp_cmp (quiet) or _Q_cmpe/_Qp_cmpe (signaling), which let us pick
// the exception behaviour independently of the predicate, and decode the
// result into an integer compare.
SDValue SparcTargetLowering::LowerF128StrictCompare(SDValue &Chain, SDValue LHS,
                                                    SDValue RHS, unsigned &SPCC,
                                                    bool IsSignaling,
                                                    const SDLoc &DL,
                                                    SelectionDAG &DAG) const {
  bool is64Bit = Subtarget->is64Bit();
  auto PtrVT = getPointerTy(DAG.getDataLayout());
  Type *RetTy = Type::getInt32Ty(*DAG.getContext());

  auto EmitCall = [&](const char *LibCall) {
    SDValue Callee = DAG.getExternalSymbol(LibCall, PtrVT);
    ArgListTy Args;
    Chain = LowerF128_LibCallArg(Chain, Args, LHS, DL, DAG);
    Chain = LowerF128_LibCallArg(Chain, Args, RHS, DL, DAG);

    TargetLowering::CallLoweringInfo CLI(DAG);
    CLI.setDebugLoc(DL).setChain(Chain).setCallee(CallingConv::C, RetTy, Callee,
                                                  std::move(Args));

    std::pair<SDValue, SDValue> CallInfo = LowerCallTo(CLI);
    Chain = CallInfo.second;
    return CallInfo.first;
  };

  auto Compare = [&](SDValue V, uint64_t C, unsigned NewSPCC) {
    SPCC = NewSPCC;
    return DAG.getNode(SPISD::CMPICC, DL, MVT::Glue, V,
                       DAG.getConstant(C, DL, V.getValueType()));
  };

  // There is no signaling equality helper. Like GCC does for iseqsig, test
  // a >= b && a <= b with _Q_fge and _Q_fle, which are both signaling.
  if (IsSignaling && (SPCC == SPCC::FCC_E || SPCC == SPCC::FCC_NE)) {
    bool Invert = SPCC == SPCC::FCC_NE;
    SDValue GE = EmitCall(is64Bit ? "_Qp_fge" : "_Q_fge");
    SDValue LE = EmitCall(is64Bit ? "_Qp_fle" : "_Q_fle");
    EVT ResVT = GE.getValueType();
    SDValue Zero = DAG.getConstant(0, DL, ResVT);
    SDValue Both = DAG.getNode(ISD::AND, DL, ResVT,
                               DAG.getSetCC(DL, ResVT, GE, Zero, ISD::SETNE),
                               DAG.getSetCC(DL, ResVT, LE, Zero, ISD::SETNE));
    return Compare(Both, 0, Invert ? SPCC::ICC_E : SPCC::ICC_NE);
  }

  bool Invert, Signaling;
  const char *LibCall =
      getF128PredicateLibCall(SPCC, is64Bit, Invert, Signaling);
  // The predicate helpers return nonzero if the predicate holds.
  if (LibCall && Signaling == IsSignaling)
    return Compare(EmitCall(LibCall), 0, Invert ? SPCC::ICC_E : SPCC::ICC_NE);

  if (IsSignaling)
    LibCall = is64Bit ? "_Qp_cmpe" : "_Q_cmpe";
  else
    LibCall = is64Bit ? "_Qp_cmp" : "_Q_cmp";
  SDValue Result = EmitCall(LibCall);
  EVT ResVT = Result.getValueType();

  auto And = [&](SDValue V, uint64_t C) {
    return DAG.getNode(ISD::AND, DL, ResVT, V, DAG.getConstant(C, DL, ResVT));
  };
  auto Add = [&](SDValue V, int64_t C) {
    return DAG.getNode(ISD::ADD, DL, ResVT, V,
                       DAG.getSignedConstant(C, DL, ResVT));
  };

  switch (SPCC) {
  default:
    llvm_unreachable("Unhandled conditional code!");
  case SPCC::FCC_L: // 1
    return Compare(Result, 1, SPCC::ICC_E);
  case SPCC::FCC_G: // 2
    return Compare(Result, 2, SPCC::ICC_E);
  case SPCC::FCC_LE: // 0, 1
    return Compare(Result, 2, SPCC::ICC_CS);
  case SPCC::FCC_GE: // 0, 2
    return Compare(And(Result, 1), 0, SPCC::ICC_E);
  case SPCC::FCC_UL: // 1, 3
    return Compare(And(Result, 1), 0, SPCC::ICC_NE);
  case SPCC::FCC_ULE: // 0, 1, 3
    return Compare(Result, 2, SPCC::ICC_NE);
  case SPCC::FCC_UG: // 2, 3
    return Compare(Result, 1, SPCC::ICC_GU);
  case SPCC::FCC_UGE: // 0, 2, 3
    return Compare(Result, 1, SPCC::ICC_NE);
  case SPCC::FCC_U: // 3
    return Compare(Result, 3, SPCC::ICC_E);
  case SPCC::FCC_O: // 0, 1, 2
    return Compare(Result, 3, SPCC::ICC_NE);
  case SPCC::FCC_LG: // 1, 2
    return Compare(Add(Result, -1), 2, SPCC::ICC_CS);
  case SPCC::FCC_UE: // 0, 3
    return Compare(And(Add(Result, 1), 2), 0, SPCC::ICC_E);
  }
}

static SDValue
LowerF128_FPEXTEND(SDValue Op, SelectionDAG &DAG,
                   const SparcTargetLowering &TLI) {
  EVT SrcVT = Op.getOperand(Op->isStrictFPOpcode() ? 1 : 0).getValueType();

  if (SrcVT == MVT::f64)
    return TLI.LowerF128Op(Op, DAG, RTLIB::FPEXT_F64_F128, 1);

  if (SrcVT == MVT::f32)
    return TLI.LowerF128Op(Op, DAG, RTLIB::FPEXT_F32_F128, 1);

  llvm_unreachable("fpextend with non-float operand!");
  return SDValue();
}

static SDValue
LowerF128_FPROUND(SDValue Op, SelectionDAG &DAG,
                  const SparcTargetLowering &TLI) {
  // FP_ROUND on f64 and f32 are legal.
  if (Op.getOperand(Op->isStrictFPOpcode() ? 1 : 0).getValueType() != MVT::f128)
    return Op;

  if (Op.getValueType() == MVT::f64)
    return TLI.LowerF128Op(Op, DAG, RTLIB::FPROUND_F128_F64, 1);
  if (Op.getValueType() == MVT::f32)
    return TLI.LowerF128Op(Op, DAG, RTLIB::FPROUND_F128_F32, 1);

  llvm_unreachable("fpround to non-float!");
  return SDValue();
}

static SDValue LowerFP_TO_SINT(SDValue Op, SelectionDAG &DAG,
                               const SparcTargetLowering &TLI,
                               bool hasHardQuad) {
  SDLoc dl(Op);
  EVT VT = Op.getValueType();
  assert(VT == MVT::i32 || VT == MVT::i64);
  bool IsStrict = Op->isStrictFPOpcode();
  SDValue Src = Op.getOperand(IsStrict ? 1 : 0);

  // Expand f128 operations to fp128 abi calls.
  if (Src.getValueType() == MVT::f128 &&
      (!hasHardQuad || !TLI.isTypeLegal(VT))) {
    RTLIB::Libcall LibFunc =
        VT == MVT::i32 ? RTLIB::FPTOSINT_F128_I32 : RTLIB::FPTOSINT_F128_I64;
    return TLI.LowerF128Op(Op, DAG, LibFunc, 1);
  }

  // Expand if the resulting type is illegal.
  if (!TLI.isTypeLegal(VT))
    return SDValue();

  // Otherwise, Convert the fp value to integer in an FP register.
  MVT FloatVT = VT == MVT::i32 ? MVT::f32 : MVT::f64;
  if (IsStrict) {
    unsigned Opc = VT == MVT::i32 ? SPISD::STRICT_FTOI : SPISD::STRICT_FTOX;
    SDValue Conv =
        DAG.getNode(Opc, dl, {FloatVT, MVT::Other}, {Op.getOperand(0), Src});
    SDValue Res = DAG.getNode(ISD::BITCAST, dl, VT, Conv);
    return DAG.getMergeValues({Res, Conv.getValue(1)}, dl);
  }

  unsigned Opc = VT == MVT::i32 ? SPISD::FTOI : SPISD::FTOX;
  Op = DAG.getNode(Opc, dl, FloatVT, Src);
  return DAG.getNode(ISD::BITCAST, dl, VT, Op);
}

static SDValue LowerSINT_TO_FP(SDValue Op, SelectionDAG &DAG,
                               const SparcTargetLowering &TLI,
                               bool hasHardQuad) {
  SDLoc dl(Op);
  bool IsStrict = Op->isStrictFPOpcode();
  SDValue Src = Op.getOperand(IsStrict ? 1 : 0);
  EVT OpVT = Src.getValueType();
  assert(OpVT == MVT::i32 || (OpVT == MVT::i64));

  EVT floatVT = (OpVT == MVT::i32) ? MVT::f32 : MVT::f64;

  // Expand f128 operations to fp128 ABI calls.
  if (Op.getValueType() == MVT::f128
      && (!hasHardQuad || !TLI.isTypeLegal(OpVT))) {
    RTLIB::Libcall LibFunc =
        OpVT == MVT::i32 ? RTLIB::SINTTOFP_I32_F128 : RTLIB::SINTTOFP_I64_F128;
    return TLI.LowerF128Op(Op, DAG, LibFunc, 1);
  }

  // Expand if the operand type is illegal.
  if (!TLI.isTypeLegal(OpVT))
    return SDValue();

  // Otherwise, Convert the int value to FP in an FP register.
  SDValue Tmp;
  auto *LD = dyn_cast<LoadSDNode>(Src);
  if (LD && Src.hasOneUse() && ISD::isNormalLoad(LD) && LD->isSimple()) {
    // Load the integer directly into an FP register instead of moving it
    // there from an integer register through the stack.
    LD->getMemOperand()->clearRanges();
    Tmp = DAG.getLoad(floatVT, dl, LD->getChain(), LD->getBasePtr(),
                      LD->getMemOperand());
    DAG.ReplaceAllUsesOfValueWith(SDValue(LD, 1), Tmp.getValue(1));
  } else {
    Tmp = DAG.getNode(ISD::BITCAST, dl, floatVT, Src);
  }
  if (IsStrict) {
    unsigned Opc = OpVT == MVT::i32 ? SPISD::STRICT_ITOF : SPISD::STRICT_XTOF;
    return DAG.getNode(Opc, dl, {Op.getValueType(), MVT::Other},
                       {Op.getOperand(0), Tmp});
  }
  unsigned opcode = (OpVT == MVT::i32)? SPISD::ITOF : SPISD::XTOF;
  return DAG.getNode(opcode, dl, Op.getValueType(), Tmp);
}

static SDValue LowerFP_TO_UINT(SDValue Op, SelectionDAG &DAG,
                               const SparcTargetLowering &TLI,
                               bool hasHardQuad) {
  EVT VT = Op.getValueType();
  SDValue Src = Op.getOperand(Op->isStrictFPOpcode() ? 1 : 0);

  // Expand if it does not involve f128 or the target has support for
  // quad floating point instructions and the resulting type is legal.
  if (Src.getValueType() != MVT::f128 || (hasHardQuad && TLI.isTypeLegal(VT)))
    return SDValue();

  assert(VT == MVT::i32 || VT == MVT::i64);

  return TLI.LowerF128Op(
      Op, DAG,
      VT == MVT::i32 ? RTLIB::FPTOUINT_F128_I32 : RTLIB::FPTOUINT_F128_I64, 1);
}

// Convert an unsigned i32 to f32, f64 or, with hard quad, f128 without 64-bit
// integer registers. The generic expansion subtracts 2^52 from a constructed
// double, which gives -0.0 for zero when rounding toward negative infinity.
static SDValue LowerUINT32_TO_FP(SDValue Op, SelectionDAG &DAG) {
  SDLoc dl(Op);
  EVT VT = Op.getValueType();
  bool IsStrict = Op->isStrictFPOpcode();
  SDValue Chain = IsStrict ? Op.getOperand(0) : SDValue();
  SDValue Src = Op.getOperand(IsStrict ? 1 : 0);

  // Convert the value as signed to f64, and add 2^32 if the sign bit was set.
  // Both steps are exact in f64, so the only rounding is the final one to f32
  // (an extension to f128 is exact).
  SDValue TwoP32 = DAG.getConstantFP(0x1p32, dl, MVT::f64);
  SDValue Conv, Adj;
  if (IsStrict) {
    Conv = DAG.getNode(ISD::STRICT_SINT_TO_FP, dl, {MVT::f64, MVT::Other},
                       {Chain, Src});
    Adj = DAG.getNode(ISD::STRICT_FADD, dl, {MVT::f64, MVT::Other},
                      {Conv.getValue(1), Conv, TwoP32});
    Chain = Adj.getValue(1);
  } else {
    Conv = DAG.getNode(ISD::SINT_TO_FP, dl, MVT::f64, Src);
    Adj = DAG.getNode(ISD::FADD, dl, MVT::f64, Conv, TwoP32);
  }
  EVT SetCCVT = DAG.getTargetLoweringInfo().getSetCCResultType(
      DAG.getDataLayout(), *DAG.getContext(), MVT::i32);
  SDValue IsNeg = DAG.getSetCC(dl, SetCCVT, Src,
                               DAG.getConstant(0, dl, MVT::i32), ISD::SETLT);
  SDValue Result = DAG.getSelect(dl, MVT::f64, IsNeg, Adj, Conv);
  if (VT != MVT::f64) {
    if (IsStrict) {
      std::pair<SDValue, SDValue> Round =
          DAG.getStrictFPExtendOrRound(Result, Chain, dl, VT);
      Result = Round.first;
      Chain = Round.second;
    } else {
      Result = DAG.getFPExtendOrRound(Result, dl, VT);
    }
  }
  if (IsStrict)
    return DAG.getMergeValues({Result, Chain}, dl);
  return Result;
}

static SDValue LowerUINT_TO_FP(SDValue Op, SelectionDAG &DAG,
                               const SparcTargetLowering &TLI,
                               bool hasHardQuad) {
  SDLoc dl(Op);
  EVT VT = Op.getValueType();
  bool IsStrict = Op->isStrictFPOpcode();
  SDValue Src = Op.getOperand(IsStrict ? 1 : 0);
  EVT OpVT = Src.getValueType();
  assert(OpVT == MVT::i32 || OpVT == MVT::i64);

  // Expand f128 operations to fp128 ABI calls if there is no hardware quad
  // support or the operand type is illegal.
  if (VT == MVT::f128 && (!hasHardQuad || !TLI.isTypeLegal(OpVT)))
    return TLI.LowerF128Op(Op, DAG,
                           OpVT == MVT::i32 ? RTLIB::UINTTOFP_I32_F128
                                            : RTLIB::UINTTOFP_I64_F128,
                           1);

  // When i64 is legal, zero-extend an i32 operand and use the signed 64-bit
  // conversion (fxtos/fxtod/fxtoq). The generic i32 expansion builds the
  // double 0x43300000:x and subtracts 2^52, which yields -0.0 for an input of
  // 0 when rounding toward negative infinity.
  if (OpVT == MVT::i32 && TLI.isTypeLegal(MVT::i64)) {
    SDValue Ext = DAG.getNode(ISD::ZERO_EXTEND, dl, MVT::i64, Src);
    if (IsStrict)
      return DAG.getNode(ISD::STRICT_SINT_TO_FP, dl, {VT, MVT::Other},
                         {Op.getOperand(0), Ext});
    return DAG.getNode(ISD::SINT_TO_FP, dl, VT, Ext);
  }

  // Without 64-bit integer registers, convert as signed and correct the
  // result. A value known to be non-negative needs no correction. InstCombine
  // marks such conversions nneg, also when the source was a signed conversion.
  if (OpVT == MVT::i32) {
    if (Op->getFlags().hasNonNeg() || DAG.SignBitIsZero(Src)) {
      if (IsStrict)
        return DAG.getNode(ISD::STRICT_SINT_TO_FP, dl, {VT, MVT::Other},
                           {Op.getOperand(0), Src});
      return DAG.getNode(ISD::SINT_TO_FP, dl, VT, Src);
    }
    return LowerUINT32_TO_FP(Op, DAG);
  }

  // For i64 to f64, the generic non-strict expansion splits the operand into
  // 2^84 and 2^52 biased halves, which also yields -0.0 for an input of 0 when
  // rounding toward negative infinity. Use the same sequence as the strict
  // expansion instead: if the sign bit is set, halve the operand keeping the
  // low bit sticky, convert with fxtod and double the result. This is correct
  // in all rounding modes and avoids the constant pool load.
  if (!IsStrict && OpVT == MVT::i64 && VT == MVT::f64 &&
      TLI.isTypeLegal(MVT::i64)) {
    if (Op->getFlags().hasNonNeg())
      return DAG.getNode(ISD::SINT_TO_FP, dl, VT, Src);

    EVT SetCCVT = TLI.getSetCCResultType(DAG.getDataLayout(), *DAG.getContext(),
                                         MVT::i64);
    SDValue SignBitTest = DAG.getSetCC(
        dl, SetCCVT, Src, DAG.getConstant(0, dl, MVT::i64), ISD::SETLT);
    SDValue Shr = DAG.getNode(ISD::SRL, dl, MVT::i64, Src,
                              DAG.getShiftAmountConstant(1, MVT::i64, dl));
    SDValue And = DAG.getNode(ISD::AND, dl, MVT::i64, Src,
                              DAG.getConstant(1, dl, MVT::i64));
    SDValue Or = DAG.getNode(ISD::OR, dl, MVT::i64, And, Shr);
    SDValue InCvt = DAG.getSelect(dl, MVT::i64, SignBitTest, Or, Src);
    SDValue Cvt = DAG.getNode(ISD::SINT_TO_FP, dl, MVT::f64, InCvt);
    SDValue Dbl = DAG.getNode(ISD::FADD, dl, MVT::f64, Cvt, Cvt);
    return DAG.getSelect(dl, MVT::f64, SignBitTest, Dbl, Cvt);
  }

  // Otherwise, use the generic expansion.
  return SDValue();
}

// Lower a constrained FP compare. The quiet form uses fcmp and the signaling
// form uses fcmpe (or the corresponding f128 libcall), and the result is
// materialized with a conditional select.
static SDValue LowerSTRICT_FSETCC(SDValue Op, SelectionDAG &DAG,
                                  const SparcTargetLowering &TLI,
                                  bool hasHardQuad, bool isV9) {
  SDLoc dl(Op);
  bool IsSignaling = Op.getOpcode() == ISD::STRICT_FSETCCS;
  SDValue Chain = Op.getOperand(0);
  SDValue LHS = Op.getOperand(1);
  SDValue RHS = Op.getOperand(2);
  ISD::CondCode CC = cast<CondCodeSDNode>(Op.getOperand(3))->get();
  EVT VT = Op.getValueType();
  unsigned SPCC = FPCondCCodeToFCC(CC);

  SDValue CompareFlag;
  unsigned SelectOpc;
  if (!hasHardQuad && LHS.getValueType() == MVT::f128) {
    CompareFlag =
        TLI.LowerF128StrictCompare(Chain, LHS, RHS, SPCC, IsSignaling, dl, DAG);
    SelectOpc = SPISD::SELECT_ICC;
  } else {
    unsigned CmpOpc;
    if (isV9)
      CmpOpc = IsSignaling ? SPISD::STRICT_CMPFCCS_V9 : SPISD::STRICT_CMPFCC_V9;
    else
      CmpOpc = IsSignaling ? SPISD::STRICT_CMPFCCS : SPISD::STRICT_CMPFCC;
    SDValue Cmp =
        DAG.getNode(CmpOpc, dl, {MVT::Other, MVT::Glue}, {Chain, LHS, RHS});
    Chain = Cmp.getValue(0);
    CompareFlag = Cmp.getValue(1);
    SelectOpc = SPISD::SELECT_FCC;
  }

  SDValue Res = DAG.getNode(SelectOpc, dl, VT, DAG.getConstant(1, dl, VT),
                            DAG.getConstant(0, dl, VT),
                            DAG.getConstant(SPCC, dl, MVT::i32), CompareFlag);
  return DAG.getMergeValues({Res, Chain}, dl);
}

// If this is a br_cc on the result of a constrained FP compare that was
// lowered into a STRICT_CMPFCC*/SELECT_FCC pair, set Chain and Glue so that
// the branch can test the FP condition codes directly instead of
// materializing the result and comparing it against zero.
//
// The compare is glued to the branch, so nothing may be scheduled between
// them, and the branch's chain must come straight from the compare. That is
// the case if the compare's output chain feeds only the branch. If it instead
// reaches the branch through a token factor used only by the branch, emit a
// new compare chained after the token factor's other operands and branch on
// that. Those operands were not ordered with respect to the compare, and the
// original compare and its select become dead.
static bool LookThroughStrictSetCC(SDValue &Chain, SDValue LHS, SDValue RHS,
                                   ISD::CondCode CC, unsigned &SPCC,
                                   SDValue &Glue, const SDLoc &DL,
                                   SelectionDAG &DAG) {
  if (CC != ISD::SETNE || !isNullConstant(RHS) ||
      LHS.getOpcode() != SPISD::SELECT_FCC || !LHS.hasOneUse() ||
      !isOneConstant(LHS.getOperand(0)) || !isNullConstant(LHS.getOperand(1)))
    return false;

  SDNode *Cmp = LHS.getOperand(3).getNode();
  switch (Cmp->getOpcode()) {
  case SPISD::STRICT_CMPFCC:
  case SPISD::STRICT_CMPFCCS:
  case SPISD::STRICT_CMPFCC_V9:
  case SPISD::STRICT_CMPFCCS_V9:
    break;
  default:
    return false;
  }

  SDValue CmpChain(Cmp, 0);
  if (!CmpChain.hasOneUse())
    return false;

  if (Chain == CmpChain) {
    Glue = SDValue(Cmp, 1);
  } else if (Chain.getOpcode() == ISD::TokenFactor && Chain.hasOneUse() &&
             is_contained(Chain->op_values(), CmpChain)) {
    SmallVector<SDValue, 8> Ops;
    for (SDValue Op : Chain->op_values())
      if (Op != CmpChain)
        Ops.push_back(Op);
    Ops.push_back(Cmp->getOperand(0));
    SDValue InChain = DAG.getNode(ISD::TokenFactor, DL, MVT::Other, Ops);
    SDValue NewCmp =
        DAG.getNode(Cmp->getOpcode(), DL, Cmp->getVTList(),
                    {InChain, Cmp->getOperand(1), Cmp->getOperand(2)});
    Chain = NewCmp.getValue(0);
    Glue = NewCmp.getValue(1);
  } else {
    return false;
  }

  SPCC = LHS.getConstantOperandVal(2);
  return true;
}

static SDValue LowerBR_CC(SDValue Op, SelectionDAG &DAG,
                          const SparcTargetLowering &TLI, bool hasHardQuad,
                          bool isV9, bool is64Bit) {
  SDValue Chain = Op.getOperand(0);
  ISD::CondCode CC = Op.getOperandCondCode(1);
  SDValue LHS = Op.getOperand(2);
  SDValue RHS = Op.getOperand(3);
  SDValue Dest = Op.getOperand(4);
  SDLoc dl(Op);
  unsigned Opc, SPCC = ~0U;

  // A brcond on the result of a lowered setcc is expanded into
  // br_cc (and X, 1), 0, setne. When X is a SELECT_[IF]CC of 1 and 0 the and
  // is a no-op, so look through it.
  if (CC == ISD::SETNE && isNullConstant(RHS) && LHS.getOpcode() == ISD::AND &&
      isOneConstant(LHS.getOperand(1)) && LHS.hasOneUse()) {
    SDValue Sel = LHS.getOperand(0);
    if ((Sel.getOpcode() == SPISD::SELECT_ICC ||
         Sel.getOpcode() == SPISD::SELECT_XCC ||
         Sel.getOpcode() == SPISD::SELECT_FCC) &&
        isOneConstant(Sel.getOperand(0)) && isNullConstant(Sel.getOperand(1)))
      LHS = Sel;
  }

  // If this is a br_cc of a "setcc", and if the setcc got lowered into
  // an CMP[IF]CC/SELECT_[IF]CC pair, find the original compared values.
  LookThroughSetCC(LHS, RHS, CC, SPCC);
  assert(LHS.getValueType() == RHS.getValueType());

  // Likewise for a constrained FP compare, branch on the FP condition codes.
  SDValue StrictCmpFlag;
  if (LookThroughStrictSetCC(Chain, LHS, RHS, CC, SPCC, StrictCmpFlag, dl, DAG))
    return DAG.getNode(isV9 ? SPISD::BRFCC_V9 : SPISD::BRFCC, dl, MVT::Other,
                       Chain, Dest, DAG.getConstant(SPCC, dl, MVT::i32),
                       StrictCmpFlag);

  // Get the condition flag.
  SDValue CompareFlag;
  if (LHS.getValueType().isInteger()) {
    // On V9 processors running in 64-bit mode, if CC compares two `i64`s
    // and the RHS is zero we might be able to use a specialized branch.
    if (is64Bit && isV9 && LHS.getValueType() == MVT::i64 &&
        isNullConstant(RHS) && !ISD::isUnsignedIntSetCC(CC))
      return DAG.getNode(SPISD::BR_REG, dl, MVT::Other, Chain, Dest,
                         DAG.getConstant(intCondCCodeToRcond(CC), dl, MVT::i32),
                         LHS);

    CompareFlag = DAG.getNode(SPISD::CMPICC, dl, MVT::Glue, LHS, RHS);
    if (SPCC == ~0U) SPCC = IntCondCCodeToICC(CC);
    if (isV9)
      // 32-bit compares use the icc flags, 64-bit uses the xcc flags.
      Opc = LHS.getValueType() == MVT::i32 ? SPISD::BPICC : SPISD::BPXCC;
    else
      // Non-v9 targets don't have xcc.
      Opc = SPISD::BRICC;
  } else {
    if (!hasHardQuad && LHS.getValueType() == MVT::f128) {
      if (SPCC == ~0U) SPCC = FPCondCCodeToFCC(CC);
      CompareFlag = TLI.LowerF128Compare(LHS, RHS, SPCC, dl, DAG);
      Opc = isV9 ? SPISD::BPICC : SPISD::BRICC;
    } else {
      unsigned CmpOpc = isV9 ? SPISD::CMPFCC_V9 : SPISD::CMPFCC;
      CompareFlag = DAG.getNode(CmpOpc, dl, MVT::Glue, LHS, RHS);
      if (SPCC == ~0U) SPCC = FPCondCCodeToFCC(CC);
      Opc = isV9 ? SPISD::BRFCC_V9 : SPISD::BRFCC;
    }
  }
  return DAG.getNode(Opc, dl, MVT::Other, Chain, Dest,
                     DAG.getConstant(SPCC, dl, MVT::i32), CompareFlag);
}

static SDValue LowerSELECT_CC(SDValue Op, SelectionDAG &DAG,
                              const SparcTargetLowering &TLI, bool hasHardQuad,
                              bool isV9, bool is64Bit) {
  SDValue LHS = Op.getOperand(0);
  SDValue RHS = Op.getOperand(1);
  ISD::CondCode CC = Op.getOperandCondCode(4);
  SDValue TrueVal = Op.getOperand(2);
  SDValue FalseVal = Op.getOperand(3);
  SDLoc dl(Op);
  unsigned Opc, SPCC = ~0U;

  // If this is a select_cc of a "setcc", and if the setcc got lowered into
  // an CMP[IF]CC/SELECT_[IF]CC pair, find the original compared values.
  LookThroughSetCC(LHS, RHS, CC, SPCC);
  assert(LHS.getValueType() == RHS.getValueType());

  SDValue CompareFlag;
  if (LHS.getValueType().isInteger()) {
    // On V9 processors running in 64-bit mode, if CC compares two `i64`s
    // and the RHS is zero we might be able to use a specialized select.
    // All SELECT_CC between any two scalar integer types are eligible for
    // lowering to specialized instructions. Additionally, f32 and f64 types
    // are also eligible, but for f128 we can only use the specialized
    // instruction when we have hardquad.
    EVT ValType = TrueVal.getValueType();
    bool IsEligibleType = ValType.isScalarInteger() || ValType == MVT::f32 ||
                          ValType == MVT::f64 ||
                          (ValType == MVT::f128 && hasHardQuad);
    if (is64Bit && isV9 && LHS.getValueType() == MVT::i64 &&
        isNullConstant(RHS) && !ISD::isUnsignedIntSetCC(CC) && IsEligibleType)
      return DAG.getNode(
          SPISD::SELECT_REG, dl, TrueVal.getValueType(), TrueVal, FalseVal,
          DAG.getConstant(intCondCCodeToRcond(CC), dl, MVT::i32), LHS);

    CompareFlag = DAG.getNode(SPISD::CMPICC, dl, MVT::Glue, LHS, RHS);
    Opc = LHS.getValueType() == MVT::i32 ?
          SPISD::SELECT_ICC : SPISD::SELECT_XCC;
    if (SPCC == ~0U) SPCC = IntCondCCodeToICC(CC);
  } else {
    if (!hasHardQuad && LHS.getValueType() == MVT::f128) {
      if (SPCC == ~0U) SPCC = FPCondCCodeToFCC(CC);
      CompareFlag = TLI.LowerF128Compare(LHS, RHS, SPCC, dl, DAG);
      Opc = SPISD::SELECT_ICC;
    } else {
      unsigned CmpOpc = isV9 ? SPISD::CMPFCC_V9 : SPISD::CMPFCC;
      CompareFlag = DAG.getNode(CmpOpc, dl, MVT::Glue, LHS, RHS);
      Opc = SPISD::SELECT_FCC;
      if (SPCC == ~0U) SPCC = FPCondCCodeToFCC(CC);
    }
  }
  return DAG.getNode(Opc, dl, TrueVal.getValueType(), TrueVal, FalseVal,
                     DAG.getConstant(SPCC, dl, MVT::i32), CompareFlag);
}

static SDValue LowerVASTART(SDValue Op, SelectionDAG &DAG,
                            const SparcTargetLowering &TLI) {
  MachineFunction &MF = DAG.getMachineFunction();
  SparcMachineFunctionInfo *FuncInfo = MF.getInfo<SparcMachineFunctionInfo>();
  auto PtrVT = TLI.getPointerTy(DAG.getDataLayout());

  // Need frame address to find the address of VarArgsFrameIndex.
  MF.getFrameInfo().setFrameAddressIsTaken(true);

  // vastart just stores the address of the VarArgsFrameIndex slot into the
  // memory location argument.
  SDLoc DL(Op);
  SDValue Offset =
      DAG.getNode(ISD::ADD, DL, PtrVT, DAG.getRegister(SP::I6, PtrVT),
                  DAG.getIntPtrConstant(FuncInfo->getVarArgsFrameOffset(), DL));
  const Value *SV = cast<SrcValueSDNode>(Op.getOperand(2))->getValue();
  return DAG.getStore(Op.getOperand(0), DL, Offset, Op.getOperand(1),
                      MachinePointerInfo(SV));
}

static SDValue LowerVAARG(SDValue Op, SelectionDAG &DAG) {
  SDNode *Node = Op.getNode();
  EVT VT = Node->getValueType(0);
  SDValue InChain = Node->getOperand(0);
  SDValue VAListPtr = Node->getOperand(1);
  EVT PtrVT = VAListPtr.getValueType();
  const Value *SV = cast<SrcValueSDNode>(Node->getOperand(2))->getValue();
  SDLoc DL(Node);
  SDValue VAList =
      DAG.getLoad(PtrVT, DL, InChain, VAListPtr, MachinePointerInfo(SV));
  // Increment the pointer, VAList, to the next vaarg.
  SDValue NextPtr = DAG.getNode(ISD::ADD, DL, PtrVT, VAList,
                                DAG.getIntPtrConstant(VT.getSizeInBits()/8,
                                                      DL));
  // Store the incremented VAList to the legalized pointer.
  InChain = DAG.getStore(VAList.getValue(1), DL, NextPtr, VAListPtr,
                         MachinePointerInfo(SV));
  // Load the actual argument out of the pointer VAList.
  // We can't count on greater alignment than the word size.
  return DAG.getLoad(
      VT, DL, InChain, VAList, MachinePointerInfo(),
      Align(std::min(PtrVT.getFixedSizeInBits(), VT.getFixedSizeInBits()) / 8));
}

static SDValue LowerSTACKADDRESS(SDValue Op, SelectionDAG &DAG,
                                 const SparcSubtarget &Subtarget) {
  SDValue Chain = Op.getOperand(0);
  EVT VT = Op->getValueType(0);
  SDLoc DL(Op);

  MCRegister SPReg = SP::O6;
  SDValue SP = DAG.getCopyFromReg(Chain, DL, SPReg, VT);

  // Unbias the stack pointer register.
  unsigned OffsetToStackStart = Subtarget.getStackPointerBias();
  // Move past the register save area: 8 in registers + 8 local registers.
  OffsetToStackStart += 16 * (Subtarget.is64Bit() ? 8 : 4);
  // Move past the struct return address slot (4 bytes) on SPARC 32-bit.
  if (!Subtarget.is64Bit())
    OffsetToStackStart += 4;

  SDValue StackAddr = DAG.getNode(ISD::ADD, DL, VT, SP,
                                  DAG.getConstant(OffsetToStackStart, DL, VT));
  return DAG.getMergeValues({StackAddr, Chain}, DL);
}

static SDValue LowerDYNAMIC_STACKALLOC(SDValue Op, SelectionDAG &DAG,
                                       const SparcSubtarget *Subtarget) {
  SDValue Chain = Op.getOperand(0);
  SDValue Size = Op.getOperand(1);
  SDValue Alignment = Op.getOperand(2);
  MaybeAlign MaybeAlignment =
      cast<ConstantSDNode>(Alignment)->getMaybeAlignValue();
  EVT VT = Size->getValueType(0);
  SDLoc dl(Op);

  unsigned SPReg = SP::O6;
  SDValue SP = DAG.getCopyFromReg(Chain, dl, SPReg, VT);

  // The resultant pointer needs to be above the register spill area
  // at the bottom of the stack.
  unsigned regSpillArea;
  if (Subtarget->is64Bit()) {
    regSpillArea = 128;
  } else {
    // On Sparc32, the size of the spill area is 92. Unfortunately,
    // that's only 4-byte aligned, not 8-byte aligned (the stack
    // pointer is 8-byte aligned). So, if the user asked for an 8-byte
    // aligned dynamic allocation, we actually need to add 96 to the
    // bottom of the stack, instead of 92, to ensure 8-byte alignment.

    // That also means adding 4 to the size of the allocation --
    // before applying the 8-byte rounding. Unfortunately, we the
    // value we get here has already had rounding applied. So, we need
    // to add 8, instead, wasting a bit more memory.

    // Further, this only actually needs to be done if the required
    // alignment is > 4, but, we've lost that info by this point, too,
    // so we always apply it.

    // (An alternative approach would be to always reserve 96 bytes
    // instead of the required 92, but then we'd waste 4 extra bytes
    // in every frame, not just those with dynamic stack allocations)

    // TODO: modify code in SelectionDAGBuilder to make this less sad.

    Size = DAG.getNode(ISD::ADD, dl, VT, Size,
                       DAG.getConstant(8, dl, VT));
    regSpillArea = 96;
  }

  int64_t Bias = Subtarget->getStackPointerBias();

  // Debias and increment SP past the reserved spill area.
  // We need the SP to point to the first usable region before calculating
  // anything to prevent any of the pointers from becoming out of alignment when
  // we rebias the SP later on.
  SDValue StartOfUsableStack = DAG.getNode(
      ISD::ADD, dl, VT, SP, DAG.getConstant(regSpillArea + Bias, dl, VT));
  SDValue AllocatedPtr =
      DAG.getNode(ISD::SUB, dl, VT, StartOfUsableStack, Size);

  bool IsOveraligned = MaybeAlignment.has_value();
  SDValue AlignedPtr =
      IsOveraligned
          ? DAG.getNode(ISD::AND, dl, VT, AllocatedPtr,
                        DAG.getSignedConstant(-MaybeAlignment->value(), dl, VT))
          : AllocatedPtr;

  // Now that we are done, restore the bias and reserved spill area.
  SDValue NewSP = DAG.getNode(ISD::SUB, dl, VT, AlignedPtr,
                              DAG.getConstant(regSpillArea + Bias, dl, VT));
  Chain = DAG.getCopyToReg(SP.getValue(1), dl, SPReg, NewSP);
  SDValue Ops[2] = {AlignedPtr, Chain};
  return DAG.getMergeValues(Ops, dl);
}


static SDValue getFLUSHW(SDValue Op, SelectionDAG &DAG) {
  SDLoc dl(Op);
  SDValue Chain = DAG.getNode(SPISD::FLUSHW,
                              dl, MVT::Other, DAG.getEntryNode());
  return Chain;
}

static SDValue getFRAMEADDR(uint64_t depth, SDValue Op, SelectionDAG &DAG,
                            const SparcSubtarget *Subtarget,
                            bool AlwaysFlush = false) {
  MachineFrameInfo &MFI = DAG.getMachineFunction().getFrameInfo();
  MFI.setFrameAddressIsTaken(true);

  EVT VT = Op.getValueType();
  SDLoc dl(Op);
  unsigned FrameReg = SP::I6;
  unsigned stackBias = Subtarget->getStackPointerBias();

  SDValue FrameAddr;
  SDValue Chain;

  // flush first to make sure the windowed registers' values are in stack
  Chain = (depth || AlwaysFlush) ? getFLUSHW(Op, DAG) : DAG.getEntryNode();

  FrameAddr = DAG.getCopyFromReg(Chain, dl, FrameReg, VT);

  unsigned Offset = (Subtarget->is64Bit()) ? (stackBias + 112) : 56;

  while (depth--) {
    SDValue Ptr = DAG.getNode(ISD::ADD, dl, VT, FrameAddr,
                              DAG.getIntPtrConstant(Offset, dl));
    FrameAddr = DAG.getLoad(VT, dl, Chain, Ptr, MachinePointerInfo());
  }
  if (Subtarget->is64Bit())
    FrameAddr = DAG.getNode(ISD::ADD, dl, VT, FrameAddr,
                            DAG.getIntPtrConstant(stackBias, dl));
  return FrameAddr;
}


static SDValue LowerFRAMEADDR(SDValue Op, SelectionDAG &DAG,
                              const SparcSubtarget *Subtarget) {

  uint64_t depth = Op.getConstantOperandVal(0);

  return getFRAMEADDR(depth, Op, DAG, Subtarget);

}

static SDValue LowerRETURNADDR(SDValue Op, SelectionDAG &DAG,
                               const SparcTargetLowering &TLI,
                               const SparcSubtarget *Subtarget) {
  MachineFunction &MF = DAG.getMachineFunction();
  MachineFrameInfo &MFI = MF.getFrameInfo();
  MFI.setReturnAddressIsTaken(true);

  EVT VT = Op.getValueType();
  SDLoc dl(Op);
  uint64_t depth = Op.getConstantOperandVal(0);

  SDValue RetAddr;
  if (depth == 0) {
    auto PtrVT = TLI.getPointerTy(DAG.getDataLayout());
    Register RetReg = MF.addLiveIn(SP::I7, TLI.getRegClassFor(PtrVT));
    RetAddr = DAG.getCopyFromReg(DAG.getEntryNode(), dl, RetReg, VT);
    return RetAddr;
  }

  // Need frame address to find return address of the caller.
  SDValue FrameAddr = getFRAMEADDR(depth - 1, Op, DAG, Subtarget, true);

  unsigned Offset = (Subtarget->is64Bit()) ? 120 : 60;
  SDValue Ptr = DAG.getNode(ISD::ADD,
                            dl, VT,
                            FrameAddr,
                            DAG.getIntPtrConstant(Offset, dl));
  RetAddr = DAG.getLoad(VT, dl, DAG.getEntryNode(), Ptr, MachinePointerInfo());

  return RetAddr;
}

static SDValue LowerF64Op(SDValue SrcReg64, const SDLoc &dl, SelectionDAG &DAG,
                          unsigned opcode) {
  assert(SrcReg64.getValueType() == MVT::f64 && "LowerF64Op called on non-double!");
  assert(opcode == ISD::FNEG || opcode == ISD::FABS);

  // Lower fneg/fabs on f64 to fneg/fabs on f32.
  // fneg f64 => fneg f32:sub_even, fmov f32:sub_odd.
  // fabs f64 => fabs f32:sub_even, fmov f32:sub_odd.

  // Note: in little-endian, the floating-point value is stored in the
  // registers are in the opposite order, so the subreg with the sign
  // bit is the highest-numbered (odd), rather than the
  // lowest-numbered (even).

  SDValue Hi32 = DAG.getTargetExtractSubreg(SP::sub_even, dl, MVT::f32,
                                            SrcReg64);
  SDValue Lo32 = DAG.getTargetExtractSubreg(SP::sub_odd, dl, MVT::f32,
                                            SrcReg64);

  if (DAG.getDataLayout().isLittleEndian())
    Lo32 = DAG.getNode(opcode, dl, MVT::f32, Lo32);
  else
    Hi32 = DAG.getNode(opcode, dl, MVT::f32, Hi32);

  SDValue DstReg64 = SDValue(DAG.getMachineNode(TargetOpcode::IMPLICIT_DEF,
                                                dl, MVT::f64), 0);
  DstReg64 = DAG.getTargetInsertSubreg(SP::sub_even, dl, MVT::f64,
                                       DstReg64, Hi32);
  DstReg64 = DAG.getTargetInsertSubreg(SP::sub_odd, dl, MVT::f64,
                                       DstReg64, Lo32);
  return DstReg64;
}

// Lower a f128 load into two f64 loads.
static SDValue LowerF128Load(SDValue Op, SelectionDAG &DAG)
{
  SDLoc dl(Op);
  LoadSDNode *LdNode = cast<LoadSDNode>(Op.getNode());
  assert(LdNode->getOffset().isUndef() && "Unexpected node type");

  Align Alignment = commonAlignment(LdNode->getBaseAlign(), 8);

  SDValue Hi64 =
      DAG.getLoad(MVT::f64, dl, LdNode->getChain(), LdNode->getBasePtr(),
                  LdNode->getPointerInfo(), Alignment);
  EVT addrVT = LdNode->getBasePtr().getValueType();
  SDValue LoPtr = DAG.getNode(ISD::ADD, dl, addrVT,
                              LdNode->getBasePtr(),
                              DAG.getConstant(8, dl, addrVT));
  SDValue Lo64 = DAG.getLoad(MVT::f64, dl, LdNode->getChain(), LoPtr,
                             LdNode->getPointerInfo().getWithOffset(8),
                             Alignment);

  SDValue SubRegEven = DAG.getTargetConstant(SP::sub_even64, dl, MVT::i32);
  SDValue SubRegOdd  = DAG.getTargetConstant(SP::sub_odd64, dl, MVT::i32);

  SDNode *InFP128 = DAG.getMachineNode(TargetOpcode::IMPLICIT_DEF,
                                       dl, MVT::f128);
  InFP128 = DAG.getMachineNode(TargetOpcode::INSERT_SUBREG, dl,
                               MVT::f128,
                               SDValue(InFP128, 0),
                               Hi64,
                               SubRegEven);
  InFP128 = DAG.getMachineNode(TargetOpcode::INSERT_SUBREG, dl,
                               MVT::f128,
                               SDValue(InFP128, 0),
                               Lo64,
                               SubRegOdd);
  SDValue OutChains[2] = { SDValue(Hi64.getNode(), 1),
                           SDValue(Lo64.getNode(), 1) };
  SDValue OutChain = DAG.getNode(ISD::TokenFactor, dl, MVT::Other, OutChains);
  SDValue Ops[2] = {SDValue(InFP128,0), OutChain};
  return DAG.getMergeValues(Ops, dl);
}

SDValue SparcTargetLowering::LowerBSWAP(SDValue Op, SelectionDAG &DAG) const {
  // We don't have an in-register bswap, so expand bswap(x) into
  // load(store-swapped(x)). The reason the swap is done during the store is
  // that on some implementations (mainly older ones) ASI-tagged memory
  // operations are not pipelined, and generally stores finish faster than
  // loads.

  MachineFunction &MF = DAG.getMachineFunction();
  MachineFrameInfo &MFI = MF.getFrameInfo();
  MVT PtrVT = getPointerTy(DAG.getDataLayout());
  SDValue Chain = DAG.getEntryNode();
  bool IsLittleEndian = DAG.getDataLayout().isLittleEndian();
  SDLoc DL(Op);

  SDValue BSwapOp = Op.getOperand(0);
  EVT VT = BSwapOp.getValueType();
  Type *Ty = VT.getTypeForEVT(*DAG.getContext());
  Align Al = DAG.getDataLayout().getPrefTypeAlign(Ty);

  // Create a stack object to serve as temporary storage.
  int TmpFI = MFI.CreateStackObject(VT.getStoreSize(), Al, false);
  SDValue TmpPtr = DAG.getFrameIndex(TmpFI, PtrVT);

  // Store-swap the value, then load it back.
  SDValue Ops[] = {Chain, BSwapOp, TmpPtr, DAG.getValueType(VT)};
  SDValue ST = DAG.getMemIntrinsicNode(
      IsLittleEndian ? SPISD::STORE_BIG : SPISD::STORE_LITTLE, DL,
      DAG.getVTList(MVT::Other), Ops, VT,
      MachinePointerInfo::getFixedStack(MF, TmpFI), std::nullopt,
      MachineMemOperand::MOStore);
  return DAG.getLoad(VT, DL, ST, TmpPtr,
                     MachinePointerInfo::getFixedStack(MF, TmpFI));
}

static SDValue LowerLOAD(SDValue Op, SelectionDAG &DAG)
{
  LoadSDNode *LdNode = cast<LoadSDNode>(Op.getNode());

  EVT MemVT = LdNode->getMemoryVT();
  if (MemVT == MVT::f128)
    return LowerF128Load(Op, DAG);

  return Op;
}

// Lower a f128 store into two f64 stores.
static SDValue LowerF128Store(SDValue Op, SelectionDAG &DAG) {
  SDLoc dl(Op);
  StoreSDNode *StNode = cast<StoreSDNode>(Op.getNode());
  assert(StNode->getOffset().isUndef() && "Unexpected node type");

  SDValue SubRegEven = DAG.getTargetConstant(SP::sub_even64, dl, MVT::i32);
  SDValue SubRegOdd  = DAG.getTargetConstant(SP::sub_odd64, dl, MVT::i32);

  SDNode *Hi64 = DAG.getMachineNode(TargetOpcode::EXTRACT_SUBREG,
                                    dl,
                                    MVT::f64,
                                    StNode->getValue(),
                                    SubRegEven);
  SDNode *Lo64 = DAG.getMachineNode(TargetOpcode::EXTRACT_SUBREG,
                                    dl,
                                    MVT::f64,
                                    StNode->getValue(),
                                    SubRegOdd);

  Align Alignment = commonAlignment(StNode->getBaseAlign(), 8);

  SDValue OutChains[2];
  OutChains[0] =
      DAG.getStore(StNode->getChain(), dl, SDValue(Hi64, 0),
                   StNode->getBasePtr(), StNode->getPointerInfo(),
                   Alignment);
  EVT addrVT = StNode->getBasePtr().getValueType();
  SDValue LoPtr = DAG.getNode(ISD::ADD, dl, addrVT,
                              StNode->getBasePtr(),
                              DAG.getConstant(8, dl, addrVT));
  OutChains[1] = DAG.getStore(StNode->getChain(), dl, SDValue(Lo64, 0), LoPtr,
                              StNode->getPointerInfo().getWithOffset(8),
                              Alignment);
  return DAG.getNode(ISD::TokenFactor, dl, MVT::Other, OutChains);
}

static SDValue LowerSTORE(SDValue Op, SelectionDAG &DAG)
{
  SDLoc dl(Op);
  StoreSDNode *St = cast<StoreSDNode>(Op.getNode());

  EVT MemVT = St->getMemoryVT();
  if (MemVT == MVT::f128)
    return LowerF128Store(Op, DAG);

  if (MemVT == MVT::i64 && St->getAlign() >= Align(8)) {
    // Custom handling for aligned i64 stores: turn it into a bitcast and a
    // v2i32 store.
    SDValue Val = DAG.getNode(ISD::BITCAST, dl, MVT::v2i32, St->getValue());
    SDValue Chain = DAG.getStore(
        St->getChain(), dl, Val, St->getBasePtr(), St->getPointerInfo(),
        St->getBaseAlign(), St->getMemOperand()->getFlags(), St->getAAInfo());
    return Chain;
  }

  return SDValue();
}

static SDValue LowerFNEGorFABS(SDValue Op, SelectionDAG &DAG, bool isV9) {
  assert((Op.getOpcode() == ISD::FNEG || Op.getOpcode() == ISD::FABS)
         && "invalid opcode");

  SDLoc dl(Op);

  if (Op.getValueType() == MVT::f64)
    return LowerF64Op(Op.getOperand(0), dl, DAG, Op.getOpcode());
  if (Op.getValueType() != MVT::f128)
    return Op;

  // Lower fabs/fneg on f128 to fabs/fneg on f64
  // fabs/fneg f128 => fabs/fneg f64:sub_even64, fmov f64:sub_odd64
  // (As with LowerF64Op, on little-endian, we need to negate the odd
  // subreg)

  SDValue SrcReg128 = Op.getOperand(0);
  SDValue Hi64 = DAG.getTargetExtractSubreg(SP::sub_even64, dl, MVT::f64,
                                            SrcReg128);
  SDValue Lo64 = DAG.getTargetExtractSubreg(SP::sub_odd64, dl, MVT::f64,
                                            SrcReg128);

  if (DAG.getDataLayout().isLittleEndian()) {
    if (isV9)
      Lo64 = DAG.getNode(Op.getOpcode(), dl, MVT::f64, Lo64);
    else
      Lo64 = LowerF64Op(Lo64, dl, DAG, Op.getOpcode());
  } else {
    if (isV9)
      Hi64 = DAG.getNode(Op.getOpcode(), dl, MVT::f64, Hi64);
    else
      Hi64 = LowerF64Op(Hi64, dl, DAG, Op.getOpcode());
  }

  SDValue DstReg128 = SDValue(DAG.getMachineNode(TargetOpcode::IMPLICIT_DEF,
                                                 dl, MVT::f128), 0);
  DstReg128 = DAG.getTargetInsertSubreg(SP::sub_even64, dl, MVT::f128,
                                        DstReg128, Hi64);
  DstReg128 = DAG.getTargetInsertSubreg(SP::sub_odd64, dl, MVT::f128,
                                        DstReg128, Lo64);
  return DstReg128;
}

static SDValue LowerATOMIC_LOAD_STORE(SDValue Op, SelectionDAG &DAG) {
  auto *AN = cast<AtomicSDNode>(Op);

  // 64-bit atomic store in 32-bit V8+ code: like GCC's atomic_storedi_1, use
  // std, which is atomic for doubleword-aligned addresses. The load side is
  // handled in ReplaceNodeResults.
  if (Op.getOpcode() == ISD::ATOMIC_STORE &&
      Op.getOperand(1).getValueType() == MVT::i64 &&
      !DAG.getSubtarget<SparcSubtarget>().is64Bit()) {
    SDLoc DL(Op);
    SDValue Val = DAG.getNode(ISD::BITCAST, DL, MVT::v2i32, Op.getOperand(1));
    return DAG.getStore(AN->getChain(), DL, Val, AN->getBasePtr(),
                        AN->getMemOperand());
  }

  if (isStrongerThanMonotonic(AN->getSuccessOrdering())) {
    // Expand with a fence.
    return SDValue();
  }

  // Monotonic load/stores are legal.
  return Op;
}

static SDValue LowerATOMIC_FENCE(SDValue Op, SelectionDAG &DAG) {
  auto Ordering = static_cast<AtomicOrdering>(Op.getConstantOperandVal(1));
  // Under TSO only sequentially consistent fences need an instruction.
  if (Ordering == AtomicOrdering::SequentiallyConsistent)
    return Op;

  // MEMBARRIER is a compiler barrier; it codegens to a no-op.
  return DAG.getNode(ISD::MEMBARRIER, SDLoc(Op), MVT::Other, Op.getOperand(0));
}

static SDValue LowerEXTRACT_VECTOR_ELT(SDValue Op, SelectionDAG &DAG) {
  SDLoc DL(Op);
  SDValue Vec = Op.getOperand(0);
  SDValue Idx = Op.getOperand(1);
  assert(Vec.getSimpleValueType() == MVT::v2i32 && "Unexpected vector type");

  // Constant indices are handled by the TableGen patterns.
  if (isa<ConstantSDNode>(Idx))
    return Op;

  EVT VT = Op.getValueType();
  EVT IdxVT = Idx.getValueType();
  SDValue Elt0 = DAG.getNode(ISD::EXTRACT_VECTOR_ELT, DL, VT, Vec,
                             DAG.getConstant(0, DL, IdxVT));
  SDValue Elt1 = DAG.getNode(ISD::EXTRACT_VECTOR_ELT, DL, VT, Vec,
                             DAG.getConstant(1, DL, IdxVT));
  return DAG.getSelectCC(DL, Idx, DAG.getConstant(0, DL, IdxVT), Elt0, Elt1,
                         ISD::SETEQ);
}

SDValue SparcTargetLowering::LowerINTRINSIC_WO_CHAIN(SDValue Op,
                                                     SelectionDAG &DAG) const {
  unsigned IntNo = Op.getConstantOperandVal(0);
  switch (IntNo) {
  default: return SDValue();    // Don't custom lower most intrinsics.
  case Intrinsic::thread_pointer: {
    EVT PtrVT = getPointerTy(DAG.getDataLayout());
    return DAG.getRegister(SP::G7, PtrVT);
  }
  }
}

// Without VIS3 the high half of a 64 x 64 multiply would come from a
// __multi3 call. Compute it inline from 32-bit pieces instead, like GCC.
static SDValue LowerMULO(SDValue Op, SelectionDAG &DAG,
                         const SparcTargetLowering &TLI) {
  SDValue LHS = Op.getOperand(0);
  SDValue RHS = Op.getOperand(1);

  // Leave multiplication by a power of two to the generic shift expansion.
  if (ConstantSDNode *C = isConstOrConstSplat(RHS))
    if (C->getAPIntValue().isPowerOf2())
      return SDValue();

  SDLoc dl(Op);
  EVT VT = LHS.getValueType();
  bool Signed = Op.getOpcode() == ISD::SMULO;
  SDValue Lo, Hi;
  TLI.forceExpandMultiply(DAG, dl, Signed, Lo, Hi, LHS, RHS);

  // The product overflows if the high half is not the extension of the low
  // half.
  SDValue Ext = Signed ? DAG.getNode(ISD::SRA, dl, VT, Lo,
                                     DAG.getShiftAmountConstant(
                                         VT.getScalarSizeInBits() - 1, VT, dl))
                       : DAG.getConstant(0, dl, VT);
  EVT SetCCVT =
      TLI.getSetCCResultType(DAG.getDataLayout(), *DAG.getContext(), VT);
  SDValue Overflow = DAG.getSetCC(dl, SetCCVT, Hi, Ext, ISD::SETNE);
  Overflow = DAG.getZExtOrTrunc(Overflow, dl, Op->getValueType(1));
  return DAG.getMergeValues({Lo, Overflow}, dl);
}

SDValue SparcTargetLowering::
LowerOperation(SDValue Op, SelectionDAG &DAG) const {

  bool hasHardQuad = Subtarget->hasHardQuad();
  bool isV9        = Subtarget->isV9();
  bool is64Bit = Subtarget->is64Bit();

  switch (Op.getOpcode()) {
  default: llvm_unreachable("Should not custom lower this!");

  case ISD::RETURNADDR:         return LowerRETURNADDR(Op, DAG, *this,
                                                       Subtarget);
  case ISD::FRAMEADDR:          return LowerFRAMEADDR(Op, DAG,
                                                      Subtarget);
  case ISD::GlobalTLSAddress:   return LowerGlobalTLSAddress(Op, DAG);
  case ISD::GlobalAddress:      return LowerGlobalAddress(Op, DAG);
  case ISD::BlockAddress:       return LowerBlockAddress(Op, DAG);
  case ISD::JumpTable:
    return makeAddress(Op, DAG);
  case ISD::ConstantPool:       return LowerConstantPool(Op, DAG);
  case ISD::FP_TO_SINT:
  case ISD::STRICT_FP_TO_SINT:
    return LowerFP_TO_SINT(Op, DAG, *this, hasHardQuad);
  case ISD::SINT_TO_FP:
  case ISD::STRICT_SINT_TO_FP:
    return LowerSINT_TO_FP(Op, DAG, *this, hasHardQuad);
  case ISD::FP_TO_UINT:
  case ISD::STRICT_FP_TO_UINT:
    return LowerFP_TO_UINT(Op, DAG, *this, hasHardQuad);
  case ISD::UINT_TO_FP:
  case ISD::STRICT_UINT_TO_FP:
    return LowerUINT_TO_FP(Op, DAG, *this, hasHardQuad);
  case ISD::STRICT_FSETCC:
  case ISD::STRICT_FSETCCS:
    return LowerSTRICT_FSETCC(Op, DAG, *this, hasHardQuad, isV9);
  case ISD::BR_CC:
    return LowerBR_CC(Op, DAG, *this, hasHardQuad, isV9, is64Bit);
  case ISD::SELECT_CC:
    return LowerSELECT_CC(Op, DAG, *this, hasHardQuad, isV9, is64Bit);
  case ISD::VASTART:            return LowerVASTART(Op, DAG, *this);
  case ISD::VAARG:              return LowerVAARG(Op, DAG);
  case ISD::DYNAMIC_STACKALLOC: return LowerDYNAMIC_STACKALLOC(Op, DAG,
                                                               Subtarget);
  case ISD::STACKADDRESS:
    return LowerSTACKADDRESS(Op, DAG, *Subtarget);

  case ISD::BSWAP:
    return LowerBSWAP(Op, DAG);

  case ISD::LOAD:               return LowerLOAD(Op, DAG);
  case ISD::STORE:              return LowerSTORE(Op, DAG);
  case ISD::FADD:
  case ISD::STRICT_FADD:
    return LowerF128Op(Op, DAG, RTLIB::ADD_F128, 2);
  case ISD::FSUB:
  case ISD::STRICT_FSUB:
    return LowerF128Op(Op, DAG, RTLIB::SUB_F128, 2);
  case ISD::FMUL:
  case ISD::STRICT_FMUL:
    return LowerF128Op(Op, DAG, RTLIB::MUL_F128, 2);
  case ISD::FDIV:
  case ISD::STRICT_FDIV:
    return LowerF128Op(Op, DAG, RTLIB::DIV_F128, 2);
  case ISD::FSQRT:
  case ISD::STRICT_FSQRT:
    return LowerF128Op(Op, DAG, RTLIB::SQRT_F128, 1);
  case ISD::FABS:
  case ISD::FNEG:               return LowerFNEGorFABS(Op, DAG, isV9);
  case ISD::FP_EXTEND:
  case ISD::STRICT_FP_EXTEND:
    return LowerF128_FPEXTEND(Op, DAG, *this);
  case ISD::FP_ROUND:
  case ISD::STRICT_FP_ROUND:
    return LowerF128_FPROUND(Op, DAG, *this);
  case ISD::ATOMIC_LOAD:
  case ISD::ATOMIC_STORE:       return LowerATOMIC_LOAD_STORE(Op, DAG);
  case ISD::ATOMIC_FENCE:
    return LowerATOMIC_FENCE(Op, DAG);
  case ISD::EXTRACT_VECTOR_ELT:
    return LowerEXTRACT_VECTOR_ELT(Op, DAG);
  case ISD::INTRINSIC_WO_CHAIN: return LowerINTRINSIC_WO_CHAIN(Op, DAG);
  case ISD::UMULO:
  case ISD::SMULO:
    return LowerMULO(Op, DAG, *this);
  }
}

SDValue SparcTargetLowering::bitcastConstantFPToInt(ConstantFPSDNode *C,
                                                    const SDLoc &DL,
                                                    SelectionDAG &DAG) const {
  APInt V = C->getValueAPF().bitcastToAPInt();
  SDValue Lo = DAG.getConstant(V.zextOrTrunc(32), DL, MVT::i32);
  SDValue Hi = DAG.getConstant(V.lshr(32).zextOrTrunc(32), DL, MVT::i32);
  if (DAG.getDataLayout().isLittleEndian())
    std::swap(Lo, Hi);
  return DAG.getBuildVector(MVT::v2i32, DL, {Hi, Lo});
}

SDValue SparcTargetLowering::PerformBITCASTCombine(SDNode *N,
                                                   DAGCombinerInfo &DCI) const {
  SDLoc dl(N);
  SDValue Src = N->getOperand(0);

  if (isa<ConstantFPSDNode>(Src) && N->getSimpleValueType(0) == MVT::v2i32 &&
      Src.getSimpleValueType() == MVT::f64)
    return bitcastConstantFPToInt(cast<ConstantFPSDNode>(Src), dl, DCI.DAG);

  return SDValue();
}

SDValue SparcTargetLowering::PerformBSWAPCombine(SDNode *N,
                                                 DAGCombinerInfo &DCI) const {
  SDLoc DL(N);
  SelectionDAG &DAG = DCI.DAG;
  SDValue Op = N->getOperand(0);
  EVT VT = N->getValueType(0);
  auto *LN = dyn_cast<LoadSDNode>(Op.getNode());

  bool IsLittleEndian = DAG.getDataLayout().isLittleEndian();
  bool IsAlignedLoad = LN && ISD::isNormalLoad(Op.getNode()) &&
                       LN->getAlign() >= VT.getScalarStoreSize();

  // Turn BSWAP (aligned-LOAD) -> ld*a #ASI_P(_L) on V9.
  if (Subtarget->isV9() && IsAlignedLoad && Op.getNode()->hasOneUse() &&
      (VT == MVT::i16 || VT == MVT::i32 ||
       (Subtarget->is64Bit() && VT == MVT::i64))) {
    SDValue Load = Op;
    auto *LD = cast<LoadSDNode>(Load);

    // Create the byte-swapping load.
    SDValue Ops[] = {LD->getChain(), LD->getBasePtr(), DAG.getValueType(VT)};

    SDValue BSLoad = DAG.getMemIntrinsicNode(
        IsLittleEndian ? SPISD::LOAD_BIG : SPISD::LOAD_LITTLE, DL,
        DAG.getVTList(VT == MVT::i64 ? MVT::i64 : MVT::i32, MVT::Other), Ops,
        LD->getMemoryVT(), LD->getMemOperand());

    // If this is an i16 load, insert the truncate.
    SDValue ResVal = BSLoad;
    if (VT == MVT::i16)
      ResVal = DAG.getNode(ISD::TRUNCATE, DL, MVT::i16, BSLoad);

    return DCI.CombineTo(N, ResVal);
  }

  return SDValue();
}

SDValue SparcTargetLowering::PerformSTORECombine(SDNode *N,
                                                 DAGCombinerInfo &DCI) const {
  SDLoc DL(N);
  SelectionDAG &DAG = DCI.DAG;
  SDValue Op = N->getOperand(1);
  EVT VT = Op.getValueType();
  EVT MemVT = cast<StoreSDNode>(N)->getMemoryVT();
  unsigned Opcode = Op.getOpcode();
  auto *SN = dyn_cast<StoreSDNode>(N);

  bool IsLittleEndian = DAG.getDataLayout().isLittleEndian();
  bool IsAlignedStore = SN && SN->getAlign() >= MemVT.getScalarStoreSize();

  // Turn aligned-STORE (BSWAP) -> st*a #ASI_P(_L) on V9.
  if (Subtarget->isV9() && Opcode == ISD::BSWAP && Op.getNode()->hasOneUse() &&
      IsAlignedStore &&
      (VT == MVT::i16 || VT == MVT::i32 ||
       (Subtarget->is64Bit() && VT == MVT::i64))) {

    // st*a can only handle simple types and it makes no sense to store less
    // than two bytes in byte-reversed order.
    if (MemVT.getSizeInBits() < 16)
      return SDValue();

    SDValue BSwapOp = Op.getOperand(0);
    // Do an any-extend to 32-bits if this is a half-word input.
    if (BSwapOp.getValueType() == MVT::i16)
      BSwapOp = DAG.getNode(ISD::ANY_EXTEND, DL, MVT::i32, BSwapOp);

    // If the type of BSWAP operand is wider than stored memory width
    // it needs to be shifted to the right side before st*a.
    if (VT.bitsGT(MemVT)) {
      unsigned Shift = VT.getSizeInBits() - MemVT.getSizeInBits();
      BSwapOp = DAG.getNode(ISD::SRL, DL, VT, BSwapOp,
                            DAG.getShiftAmountConstant(Shift, VT, DL));
    }

    SDValue Ops[] = {N->getOperand(0), BSwapOp, N->getOperand(2),
                     DAG.getValueType(MemVT)};
    return DAG.getMemIntrinsicNode(
        IsLittleEndian ? SPISD::STORE_BIG : SPISD::STORE_LITTLE, DL,
        DAG.getVTList(MVT::Other), Ops, cast<StoreSDNode>(N)->getMemoryVT(),
        cast<StoreSDNode>(N)->getMemOperand());
  }

  return SDValue();
}

// With soft-float in 32-bit mode, fp128 is softened before the compares are
// lowered, and a softened compare calls a __*tf2 routine, which 32-bit SPARC
// does not have. Lower fp128 compares to the _Q_* routines first, as with an
// FPU and as GCC does.
static SDValue
performSoftF128CompareCombine(SDNode *N, TargetLowering::DAGCombinerInfo &DCI,
                              const SparcTargetLowering &TLI,
                              const SparcSubtarget &Subtarget) {
  if (!DCI.isBeforeLegalize())
    return SDValue();
  unsigned Opc = N->getOpcode();
  bool IsStrict = Opc == ISD::STRICT_FSETCC || Opc == ISD::STRICT_FSETCCS;
  unsigned LHSOpNo = IsStrict ? 1 : Opc == ISD::BR_CC ? 2 : 0;
  EVT OpVT = N->getOperand(LHSOpNo).getValueType();
  if (OpVT.getScalarType() != MVT::f128)
    return SDValue();

  SelectionDAG &DAG = DCI.DAG;
  SDLoc DL(N);

  // Split a vector compare into scalar compares, which are combined in turn.
  if (OpVT.isVector()) {
    if (!IsStrict)
      return DAG.UnrollVectorOp(N);
    EVT ResVT = N->getValueType(0);
    EVT ResEltVT = ResVT.getVectorElementType();
    SmallVector<SDValue, 4> Elts, Chains;
    for (unsigned I = 0, E = OpVT.getVectorNumElements(); I != E; ++I) {
      SDValue Idx = DAG.getVectorIdxConstant(I, DL);
      SDValue LHS = DAG.getNode(ISD::EXTRACT_VECTOR_ELT, DL, MVT::f128,
                                N->getOperand(1), Idx);
      SDValue RHS = DAG.getNode(ISD::EXTRACT_VECTOR_ELT, DL, MVT::f128,
                                N->getOperand(2), Idx);
      SDValue Cmp = DAG.getNode(Opc, DL, {ResEltVT, MVT::Other},
                                {N->getOperand(0), LHS, RHS, N->getOperand(3)});
      Elts.push_back(Cmp);
      Chains.push_back(Cmp.getValue(1));
    }
    SDValue Chain = DAG.getNode(ISD::TokenFactor, DL, MVT::Other, Chains);
    return DCI.CombineTo(N, DAG.getBuildVector(ResVT, DL, Elts), Chain);
  }

  bool IsV9 = Subtarget.isV9();
  switch (Opc) {
  case ISD::STRICT_FSETCC:
  case ISD::STRICT_FSETCCS: {
    SDValue Chain = N->getOperand(0);
    ISD::CondCode CC = cast<CondCodeSDNode>(N->getOperand(3))->get();
    unsigned SPCC = FPCondCCodeToFCC(CC);
    SDValue CompareFlag =
        TLI.LowerF128StrictCompare(Chain, N->getOperand(1), N->getOperand(2),
                                   SPCC, Opc == ISD::STRICT_FSETCCS, DL, DAG);
    // The result may still be i1 here, so select an i32 and truncate it.
    SDValue Res = DAG.getNode(SPISD::SELECT_ICC, DL, MVT::i32,
                              DAG.getConstant(1, DL, MVT::i32),
                              DAG.getConstant(0, DL, MVT::i32),
                              DAG.getConstant(SPCC, DL, MVT::i32), CompareFlag);
    Res = DAG.getZExtOrTrunc(Res, DL, N->getValueType(0));
    return DCI.CombineTo(N, Res, Chain);
  }
  case ISD::BR_CC:
    return LowerBR_CC(SDValue(N, 0), DAG, TLI, /*hasHardQuad=*/false, IsV9,
                      /*is64Bit=*/false);
  case ISD::SELECT_CC:
    return LowerSELECT_CC(SDValue(N, 0), DAG, TLI, /*hasHardQuad=*/false, IsV9,
                          /*is64Bit=*/false);
  case ISD::SETCC: {
    // The result may still be i1 here, so select an i32 and truncate it.
    SDValue Select = DAG.getSelectCC(
        DL, N->getOperand(0), N->getOperand(1),
        DAG.getConstant(1, DL, MVT::i32), DAG.getConstant(0, DL, MVT::i32),
        cast<CondCodeSDNode>(N->getOperand(2))->get());
    Select = LowerSELECT_CC(Select, DAG, TLI, /*hasHardQuad=*/false, IsV9,
                            /*is64Bit=*/false);
    return DAG.getZExtOrTrunc(Select, DL, N->getValueType(0));
  }
  }
  return SDValue();
}

SDValue SparcTargetLowering::PerformDAGCombine(SDNode *N,
                                               DAGCombinerInfo &DCI) const {
  switch (N->getOpcode()) {
  default:
    break;
  case ISD::SETCC:
  case ISD::SELECT_CC:
  case ISD::BR_CC:
  case ISD::STRICT_FSETCC:
  case ISD::STRICT_FSETCCS:
    return performSoftF128CompareCombine(N, DCI, *this, *Subtarget);
  case ISD::BITCAST:
    return PerformBITCASTCombine(N, DCI);
  case ISD::BSWAP:
    return PerformBSWAPCombine(N, DCI);
  case ISD::STORE:
    return PerformSTORECombine(N, DCI);
  }
  return SDValue();
}

static MachineBasicBlock *emitReadCycleCounter(MachineInstr &MI,
                                               MachineBasicBlock *BB) {
  MachineFunction &MF = *BB->getParent();
  const BasicBlock *LLVMBB = BB->getBasicBlock();
  MachineFunction::iterator It = ++BB->getIterator();
  MachineBasicBlock *LoopMBB = MF.CreateMachineBasicBlock(LLVMBB);
  MachineBasicBlock *DoneMBB = MF.CreateMachineBasicBlock(LLVMBB);
  MF.insert(It, LoopMBB);
  MF.insert(It, DoneMBB);

  DoneMBB->splice(DoneMBB->begin(), BB,
                  std::next(MachineBasicBlock::iterator(MI)), BB->end());
  DoneMBB->transferSuccessorsAndUpdatePHIs(BB);
  BB->addSuccessor(LoopMBB);
  LoopMBB->addSuccessor(LoopMBB);
  LoopMBB->addSuccessor(DoneMBB);

  const TargetInstrInfo &TII = *MF.getSubtarget().getInstrInfo();
  MachineRegisterInfo &MRI = MF.getRegInfo();
  Register Lo = MI.getOperand(0).getReg();
  Register Hi = MI.getOperand(1).getReg();
  Register HiAgain = MRI.createVirtualRegister(&SP::IntRegsRegClass);
  DebugLoc DL = MI.getDebugLoc();

  BuildMI(LoopMBB, DL, TII.get(SP::RDASR), Hi).addReg(SP::ASR22);
  BuildMI(LoopMBB, DL, TII.get(SP::RDASR), Lo).addReg(SP::ASR23);
  BuildMI(LoopMBB, DL, TII.get(SP::RDASR), HiAgain).addReg(SP::ASR22);
  BuildMI(LoopMBB, DL, TII.get(SP::SUBCCrr), SP::G0).addReg(Hi).addReg(HiAgain);
  BuildMI(LoopMBB, DL, TII.get(SP::BCOND)).addMBB(LoopMBB).addImm(SPCC::ICC_NE);

  MI.eraseFromParent();
  return DoneMBB;
}

MachineBasicBlock *
SparcTargetLowering::EmitInstrWithCustomInserter(MachineInstr &MI,
                                                 MachineBasicBlock *BB) const {
  switch (MI.getOpcode()) {
  default:
    llvm_unreachable("Unknown custom-inserter instruction");
  case SP::ReadCycleCounter:
    return emitReadCycleCounter(MI, BB);
  case SP::SELECT_CC_Int_ICC:
  case SP::SELECT_CC_FP_ICC:
  case SP::SELECT_CC_DFP_ICC:
  case SP::SELECT_CC_QFP_ICC:
    if (Subtarget->isV9())
      return expandSelectCC(MI, BB, SP::BPICC);
    return expandSelectCC(MI, BB, SP::BCOND);
  case SP::SELECT_CC_Int_XCC:
  case SP::SELECT_CC_FP_XCC:
  case SP::SELECT_CC_DFP_XCC:
  case SP::SELECT_CC_QFP_XCC:
    return expandSelectCC(MI, BB, SP::BPXCC);
  case SP::SELECT_CC_Int_FCC:
  case SP::SELECT_CC_FP_FCC:
  case SP::SELECT_CC_DFP_FCC:
  case SP::SELECT_CC_QFP_FCC:
    if (Subtarget->isV9())
      return expandSelectCC(MI, BB, SP::FBCOND_V9);
    return expandSelectCC(MI, BB, SP::FBCOND);
  }
}

MachineBasicBlock *
SparcTargetLowering::expandSelectCC(MachineInstr &MI, MachineBasicBlock *BB,
                                    unsigned BROpcode) const {
  const TargetInstrInfo &TII = *Subtarget->getInstrInfo();
  DebugLoc dl = MI.getDebugLoc();
  unsigned CC = (SPCC::CondCodes)MI.getOperand(3).getImm();

  // To "insert" a SELECT_CC instruction, we actually have to insert the
  // triangle control-flow pattern. The incoming instruction knows the
  // destination vreg to set, the condition code register to branch on, the
  // true/false values to select between, and the condition code for the branch.
  //
  // We produce the following control flow:
  //     ThisMBB
  //     |  \
  //     |  IfFalseMBB
  //     | /
  //    SinkMBB
  const BasicBlock *LLVM_BB = BB->getBasicBlock();
  MachineFunction::iterator It = ++BB->getIterator();

  MachineBasicBlock *ThisMBB = BB;
  MachineFunction *F = BB->getParent();
  MachineBasicBlock *IfFalseMBB = F->CreateMachineBasicBlock(LLVM_BB);
  MachineBasicBlock *SinkMBB = F->CreateMachineBasicBlock(LLVM_BB);
  F->insert(It, IfFalseMBB);
  F->insert(It, SinkMBB);

  // Transfer the remainder of ThisMBB and its successor edges to SinkMBB.
  SinkMBB->splice(SinkMBB->begin(), ThisMBB,
                  std::next(MachineBasicBlock::iterator(MI)), ThisMBB->end());
  SinkMBB->transferSuccessorsAndUpdatePHIs(ThisMBB);

  // Set the new successors for ThisMBB.
  ThisMBB->addSuccessor(IfFalseMBB);
  ThisMBB->addSuccessor(SinkMBB);

  BuildMI(ThisMBB, dl, TII.get(BROpcode))
    .addMBB(SinkMBB)
    .addImm(CC);

  // IfFalseMBB just falls through to SinkMBB.
  IfFalseMBB->addSuccessor(SinkMBB);

  // %Result = phi [ %TrueValue, ThisMBB ], [ %FalseValue, IfFalseMBB ]
  BuildMI(*SinkMBB, SinkMBB->begin(), dl, TII.get(SP::PHI),
          MI.getOperand(0).getReg())
      .addReg(MI.getOperand(1).getReg())
      .addMBB(ThisMBB)
      .addReg(MI.getOperand(2).getReg())
      .addMBB(IfFalseMBB);

  MI.eraseFromParent(); // The pseudo instruction is gone now.
  return SinkMBB;
}

//===----------------------------------------------------------------------===//
//                         Sparc Inline Assembly Support
//===----------------------------------------------------------------------===//

/// getConstraintType - Given a constraint letter, return the type of
/// constraint it is for this target.
SparcTargetLowering::ConstraintType
SparcTargetLowering::getConstraintType(StringRef Constraint) const {
  if (Constraint.size() == 1) {
    switch (Constraint[0]) {
    default:  break;
    case 'r':
    case 'f':
    case 'e':
      return C_RegisterClass;
    case 'I': // SIMM13
    case 'J': // Zero
    case 'K': // 32-bit constant with the low 10 bits clear (sethi)
    case 'L': // SIMM11
    case 'M': // SIMM10
    case 'N': // Unsigned 32-bit constant with the low 10 bits clear (sethi)
    case 'O': // The constant 4096
      return C_Immediate;
    }
  }

  return TargetLowering::getConstraintType(Constraint);
}

/// isValidImmForConstraint - Return true if constraint is satisfied
static bool isValidImmForConstraint(char Constraint, int64_t Val) {
  switch (Constraint) {
  case 'I':
    return isInt<13>(Val);
  case 'J':
    return Val == 0;
  case 'K':
    return (isInt<32>(Val) || isUInt<32>(Val)) && (Val & 0x3ff) == 0;
  case 'L':
    return isInt<11>(Val);
  case 'M':
    return isInt<10>(Val);
  case 'N':
    return isUInt<32>(Val) && (Val & 0x3ff) == 0;
  case 'O':
    return Val == 4096;
  default:
    return false;
  }
}

TargetLowering::ConstraintWeight SparcTargetLowering::
getSingleConstraintMatchWeight(AsmOperandInfo &info,
                               const char *constraint) const {
  ConstraintWeight weight = CW_Invalid;
  Value *CallOperandVal = info.CallOperandVal;
  // If we don't have a value, we can't do a match,
  // but allow it at the lowest weight.
  if (!CallOperandVal)
    return CW_Default;

  // Look at the constraint type.
  switch (*constraint) {
  default:
    weight = TargetLowering::getSingleConstraintMatchWeight(info, constraint);
    break;
  case 'I': // SIMM13
  case 'J':
  case 'K':
  case 'L':
  case 'M':
  case 'N':
  case 'O':
    if (ConstantInt *C = dyn_cast<ConstantInt>(info.CallOperandVal)) {
      if (isValidImmForConstraint(*constraint, C->getSExtValue()))
        weight = CW_Constant;
    }
    break;
  }
  return weight;
}

/// LowerAsmOperandForConstraint - Lower the specified operand into the Ops
/// vector.  If it is invalid, don't add anything to Ops.
void SparcTargetLowering::LowerAsmOperandForConstraint(
    SDValue Op, StringRef Constraint, std::vector<SDValue> &Ops,
    SelectionDAG &DAG) const {
  SDValue Result;

  // Only support length 1 constraints for now.
  if (Constraint.size() > 1)
    return;

  char ConstraintLetter = Constraint[0];
  switch (ConstraintLetter) {
  default: break;
  case 'I':
  case 'J':
  case 'K':
  case 'L':
  case 'M':
  case 'N':
  case 'O':
    if (ConstantSDNode *C = dyn_cast<ConstantSDNode>(Op)) {
      if (isValidImmForConstraint(ConstraintLetter, C->getSExtValue())) {
        Result = DAG.getSignedTargetConstant(C->getSExtValue(), SDLoc(Op),
                                             Op.getValueType());
        break;
      }
      return;
    }
  }

  if (Result.getNode()) {
    Ops.push_back(Result);
    return;
  }
  TargetLowering::LowerAsmOperandForConstraint(Op, Constraint, Ops, DAG);
}

std::pair<unsigned, const TargetRegisterClass *>
SparcTargetLowering::getRegForInlineAsmConstraint(const TargetRegisterInfo *TRI,
                                                  StringRef Constraint,
                                                  MVT VT) const {
  if (Constraint.empty())
    return std::make_pair(0U, nullptr);

  if (Constraint.size() == 1) {
    // With soft-float there are no floating-point registers, as in GCC.
    // This will generate an error message.
    if ((Constraint[0] == 'f' || Constraint[0] == 'e') &&
        Subtarget->useSoftFloat())
      return std::make_pair(0U, nullptr);

    switch (Constraint[0]) {
    case 'r':
      if (VT == MVT::v2i32)
        return std::make_pair(0U, &SP::IntPairRegClass);
      else if (Subtarget->is64Bit())
        return std::make_pair(0U, &SP::I64RegsRegClass);
      else
        return std::make_pair(0U, &SP::IntRegsRegClass);
    case 'f':
      if (VT == MVT::f32 || VT == MVT::i32)
        return std::make_pair(0U, &SP::FPRegsRegClass);
      else if (VT == MVT::f64 || VT == MVT::i64)
        return std::make_pair(0U, &SP::LowDFPRegsRegClass);
      else if (VT == MVT::f128)
        return std::make_pair(0U, &SP::LowQFPRegsRegClass);
      // This will generate an error message
      return std::make_pair(0U, nullptr);
    case 'e':
      if (VT == MVT::f32 || VT == MVT::i32)
        return std::make_pair(0U, &SP::FPRegsRegClass);
      else if (VT == MVT::f64 || VT == MVT::i64 )
        return std::make_pair(0U, &SP::DFPRegsRegClass);
      else if (VT == MVT::f128)
        return std::make_pair(0U, &SP::QFPRegsRegClass);
      // This will generate an error message
      return std::make_pair(0U, nullptr);
    }
  }

  if (Constraint.front() != '{')
    return std::make_pair(0U, nullptr);

  assert(Constraint.back() == '}' && "Not a brace enclosed constraint?");
  StringRef RegName(Constraint.data() + 1, Constraint.size() - 2);
  if (RegName.empty())
    return std::make_pair(0U, nullptr);

  unsigned CCReg = StringSwitch<unsigned>(RegName)
                       .Cases({"cc", "icc"}, SP::ICC)
                       .Case("fcc0", SP::FCC0)
                       .Case("fcc1", SP::FCC1)
                       .Case("fcc2", SP::FCC2)
                       .Case("fcc3", SP::FCC3)
                       .Default(0);
  if (CCReg == SP::ICC)
    return std::make_pair(CCReg, &SP::ICCRegsRegClass);
  if (CCReg)
    return std::make_pair(CCReg, &SP::FCCRegsRegClass);

  unsigned long long RegNo;
  // Handle numbered register aliases.
  if (RegName[0] == 'r' &&
      getAsUnsignedInteger(RegName.begin() + 1, 10, RegNo)) {
    // r0-r7   -> g0-g7
    // r8-r15  -> o0-o7
    // r16-r23 -> l0-l7
    // r24-r31 -> i0-i7
    if (RegNo > 31)
      return std::make_pair(0U, nullptr);
    const char RegTypes[] = {'g', 'o', 'l', 'i'};
    char RegType = RegTypes[RegNo / 8];
    char RegIndex = '0' + (RegNo % 8);
    char Tmp[] = {'{', RegType, RegIndex, '}', 0};
    return getRegForInlineAsmConstraint(TRI, Tmp, VT);
  }

  // %f32-%f62 exist only as the double registers D16-D31, whose names are
  // d16-d31. A clobber has no value type, so map its even %f32-%f62 names to
  // those registers here.
  if (VT == MVT::Other && RegName[0] == 'f' &&
      !RegName.drop_front().getAsInteger(10, RegNo) && RegNo >= 32) {
    if (RegNo > 62 || RegNo % 2 != 0)
      return std::make_pair(0U, nullptr);
    return getRegForInlineAsmConstraint(
        TRI, StringRef("{d" + utostr(RegNo / 2) + "}"), VT);
  }

  // Rewrite the fN constraint according to the value type if needed.
  if (VT != MVT::f32 && VT != MVT::Other && RegName[0] == 'f' &&
      getAsUnsignedInteger(RegName.begin() + 1, 10, RegNo)) {
    if (VT == MVT::f64 && (RegNo % 2 == 0)) {
      return getRegForInlineAsmConstraint(
          TRI, StringRef("{d" + utostr(RegNo / 2) + "}"), VT);
    } else if (VT == MVT::f128 && (RegNo % 4 == 0)) {
      return getRegForInlineAsmConstraint(
          TRI, StringRef("{q" + utostr(RegNo / 4) + "}"), VT);
    } else {
      return std::make_pair(0U, nullptr);
    }
  }

  auto ResultPair =
      TargetLowering::getRegForInlineAsmConstraint(TRI, Constraint, VT);
  if (!ResultPair.second)
    return std::make_pair(0U, nullptr);

  // V8 has only %f0-%f31, so there is no D16-D31 or Q8-Q15.
  if (!Subtarget->isV9()) {
    MCRegister Reg = ResultPair.first;
    if ((SP::DFPRegsRegClass.contains(Reg) &&
         !SP::LowDFPRegsRegClass.contains(Reg)) ||
        (SP::QFPRegsRegClass.contains(Reg) &&
         !SP::LowQFPRegsRegClass.contains(Reg)))
      return std::make_pair(0U, nullptr);
  }

  // CanonicalFPRegs exists only for the assembler, and it comes first in
  // the register class list, so the generic lookup returns it for %f32-%f62
  // (D16-D31). Use the allocatable class of the register instead, which has
  // the right value type.
  if (ResultPair.second == &SP::CanonicalFPRegsRegClass)
    ResultPair.second = SP::DFPRegsRegClass.contains(ResultPair.first)
                            ? &SP::DFPRegsRegClass
                            : &SP::FPRegsRegClass;

  // Force the use of I64Regs over IntRegs for 64-bit values.
  if (Subtarget->is64Bit() && VT == MVT::i64) {
    assert(ResultPair.second == &SP::IntRegsRegClass &&
           "Unexpected register class");
    return std::make_pair(ResultPair.first, &SP::I64RegsRegClass);
  }

  return ResultPair;
}

bool
SparcTargetLowering::isOffsetFoldingLegal(const GlobalAddressSDNode *GA) const {
  // The Sparc target isn't yet aware of offsets.
  return false;
}

void SparcTargetLowering::ReplaceNodeResults(SDNode *N,
                                             SmallVectorImpl<SDValue>& Results,
                                             SelectionDAG &DAG) const {

  SDLoc dl(N);

  RTLIB::Libcall libCall = RTLIB::UNKNOWN_LIBCALL;

  switch (N->getOpcode()) {
  default:
    llvm_unreachable("Do not know how to custom type legalize this operation!");

  case ISD::FP_TO_SINT:
  case ISD::FP_TO_UINT:
  case ISD::STRICT_FP_TO_SINT:
  case ISD::STRICT_FP_TO_UINT: {
    bool IsStrict = N->isStrictFPOpcode();
    // Custom lower only if it involves f128 or i64.
    if (N->getOperand(IsStrict ? 1 : 0).getValueType() != MVT::f128 ||
        N->getValueType(0) != MVT::i64)
      return;
    libCall = ((N->getOpcode() == ISD::FP_TO_SINT ||
                N->getOpcode() == ISD::STRICT_FP_TO_SINT)
                   ? RTLIB::FPTOSINT_F128_I64
                   : RTLIB::FPTOUINT_F128_I64);

    SDValue Res = LowerF128Op(SDValue(N, 0), DAG, libCall, 1);
    Results.push_back(Res);
    if (IsStrict)
      Results.push_back(Res.getValue(1));
    return;
  }
  case ISD::MUL: {
    // Without VIS3, expand a widening 64 x 64 -> 128 multiply inline instead
    // of calling __multi3. A full 128 x 128 multiply keeps the libcall.
    assert(N->getValueType(0) == MVT::i128 && "Unexpected custom MUL");
    SDValue LHS = N->getOperand(0);
    SDValue RHS = N->getOperand(1);
    bool Signed;
    if (DAG.computeKnownBits(LHS).countMinLeadingZeros() >= 64 &&
        DAG.computeKnownBits(RHS).countMinLeadingZeros() >= 64)
      Signed = false;
    else if (DAG.ComputeNumSignBits(LHS) > 64 &&
             DAG.ComputeNumSignBits(RHS) > 64)
      Signed = true;
    else
      return;

    SDValue L = DAG.getNode(ISD::TRUNCATE, dl, MVT::i64, LHS);
    SDValue R = DAG.getNode(ISD::TRUNCATE, dl, MVT::i64, RHS);
    SDValue Lo, Hi;
    forceExpandMultiply(DAG, dl, Signed, Lo, Hi, L, R);
    Results.push_back(DAG.getNode(ISD::BUILD_PAIR, dl, MVT::i128, Lo, Hi));
    return;
  }
  case ISD::READCYCLECOUNTER:
  case ISD::READSTEADYCOUNTER: {
    assert(Subtarget->hasLeonCycleCounter());
    SDVTList VTs = DAG.getVTList(MVT::i32, MVT::i32, MVT::Other);
    SDValue Counter =
        DAG.getNode(SPISD::READ_CYCLE_COUNTER, dl, VTs, N->getOperand(0));
    Results.push_back(DAG.getNode(ISD::BUILD_PAIR, dl, MVT::i64, Counter,
                                  Counter.getValue(1)));
    Results.push_back(Counter.getValue(2));
    return;
  }
  case ISD::SINT_TO_FP:
  case ISD::UINT_TO_FP:
  case ISD::STRICT_SINT_TO_FP:
  case ISD::STRICT_UINT_TO_FP: {
    bool IsStrict = N->isStrictFPOpcode();
    // Custom lower only if it involves f128 or i64.
    if (N->getValueType(0) != MVT::f128 ||
        N->getOperand(IsStrict ? 1 : 0).getValueType() != MVT::i64)
      return;

    libCall = ((N->getOpcode() == ISD::SINT_TO_FP ||
                N->getOpcode() == ISD::STRICT_SINT_TO_FP)
                   ? RTLIB::SINTTOFP_I64_F128
                   : RTLIB::UINTTOFP_I64_F128);

    SDValue Res = LowerF128Op(SDValue(N, 0), DAG, libCall, 1);
    Results.push_back(Res);
    if (IsStrict)
      Results.push_back(Res.getValue(1));
    return;
  }
  case ISD::LOAD: {
    LoadSDNode *Ld = cast<LoadSDNode>(N);
    // Custom handling only for aligned i64 loads: turn i64 load into a v2i32
    // load, and a bitcast.
    if (Ld->getValueType(0) != MVT::i64 || Ld->getMemoryVT() != MVT::i64 ||
        Ld->getAlign() < Align(8))
      return;

    SDLoc dl(N);
    SDValue LoadRes = DAG.getExtLoad(
        Ld->getExtensionType(), dl, MVT::v2i32, Ld->getChain(),
        Ld->getBasePtr(), Ld->getPointerInfo(), MVT::v2i32, Ld->getBaseAlign(),
        Ld->getMemOperand()->getFlags(), Ld->getAAInfo());

    SDValue Res = DAG.getNode(ISD::BITCAST, dl, MVT::i64, LoadRes);
    Results.push_back(Res);
    Results.push_back(LoadRes.getValue(1));
    return;
  }
  case ISD::ATOMIC_LOAD: {
    // 64-bit atomic load in 32-bit V8+ code: like GCC's atomic_loaddi_1, use
    // ldd, which is atomic for doubleword-aligned addresses. Ordering is
    // handled by the fences AtomicExpand inserted around it.
    auto *AN = cast<AtomicSDNode>(N);
    assert(AN->getMemoryVT() == MVT::i64 && !Subtarget->is64Bit());
    SDValue LoadRes = DAG.getLoad(MVT::v2i32, dl, AN->getChain(),
                                  AN->getBasePtr(), AN->getMemOperand());
    Results.push_back(DAG.getNode(ISD::BITCAST, dl, MVT::i64, LoadRes));
    Results.push_back(LoadRes.getValue(1));
    return;
  }
  case ISD::ATOMIC_CMP_SWAP: {
    // 64-bit compare-and-swap in 32-bit V8+ code. See CASX_V8PLUS.
    auto *AN = cast<AtomicSDNode>(N);
    assert(AN->getMemoryVT() == MVT::i64 && !Subtarget->is64Bit());
    auto [CmpLo, CmpHi] =
        DAG.SplitScalar(N->getOperand(2), dl, MVT::i32, MVT::i32);
    auto [NewLo, NewHi] =
        DAG.SplitScalar(N->getOperand(3), dl, MVT::i32, MVT::i32);
    SDValue Ops[] = {N->getOperand(1), CmpHi, CmpLo, NewHi, NewLo,
                     N->getOperand(0)};
    MachineSDNode *CAS = DAG.getMachineNode(
        SP::CASX_V8PLUS, dl,
        DAG.getVTList(MVT::i32, MVT::i32, MVT::i32, MVT::Other), Ops);
    DAG.setNodeMemRefs(CAS, {AN->getMemOperand()});
    DAG.getMachineFunction()
        .getInfo<SparcMachineFunctionInfo>()
        ->setUsesV8PlusRegs();
    SDValue Hi(CAS, 0), Lo(CAS, 1);
    Results.push_back(DAG.getNode(ISD::BUILD_PAIR, dl, MVT::i64, Lo, Hi));
    Results.push_back(SDValue(CAS, 3));
    return;
  }
  }
}

// Override to enable LOAD_STACK_GUARD lowering on Linux.
bool SparcTargetLowering::useLoadStackGuardNode(const Module &M) const {
  if (!Subtarget->getTargetTriple().isOSLinux())
    return TargetLowering::useLoadStackGuardNode(M);
  return true;
}

bool SparcTargetLowering::isFNegFree(EVT VT) const {
  if (Subtarget->isVIS3())
    return VT == MVT::f32 || VT == MVT::f64;
  return false;
}

TargetLowering::FPImmAction
SparcTargetLowering::getFPImmAction(const APFloat &Imm, EVT VT,
                                    bool ForCodeSize) const {
  if (VT != MVT::f32 && VT != MVT::f64)
    return FPImmAction::ConstantPool;
  if (Subtarget->isVIS() && Imm.isZero())
    return FPImmAction::Legal;
  // Check for +/-0.5.
  if (Subtarget->isVIS3() && Imm.getExactLog2Abs() == -1)
    return FPImmAction::Legal;
  return FPImmAction::ConstantPool;
}

bool SparcTargetLowering::isCtlzFast() const { return Subtarget->isVIS3(); }

bool SparcTargetLowering::isCheapToSpeculateCttz(Type *Ty) const {
  // We lack native cttz, however,
  // On 64-bit targets it is cheap to implement it in terms of popc.
  if (Subtarget->is64Bit() && Subtarget->usePopc())
    return true;
  // Otherwise, implementing cttz in terms of ctlz is still cheap.
  return isCheapToSpeculateCtlz(Ty);
}

bool SparcTargetLowering::isFMAFasterThanFMulAndFAdd(const MachineFunction &MF,
                                                     EVT VT) const {
  return Subtarget->isUA2007() && !Subtarget->useSoftFloat();
}

void SparcTargetLowering::AdjustInstrPostInstrSelection(MachineInstr &MI,
                                                        SDNode *Node) const {
  assert(MI.getOpcode() == SP::SUBCCrr || MI.getOpcode() == SP::SUBCCri);
  // If the result is dead, replace it with %g0.
  if (!Node->hasAnyUseOfValue(0))
    MI.getOperand(0).setReg(SP::G0);
}

Instruction *SparcTargetLowering::emitLeadingFence(IRBuilderBase &Builder,
                                                   Instruction *Inst,
                                                   AtomicOrdering Ord) const {
  // LEON only implements TSO.
  if (Subtarget->isLeon())
    return nullptr;

  bool HasStoreSemantics =
      isa<AtomicCmpXchgInst, AtomicRMWInst, StoreInst>(Inst);
  if (HasStoreSemantics && isReleaseOrStronger(Ord))
    return Builder.CreateFence(AtomicOrdering::Release);
  return nullptr;
}

Instruction *SparcTargetLowering::emitTrailingFence(IRBuilderBase &Builder,
                                                    Instruction *Inst,
                                                    AtomicOrdering Ord) const {
  // V8 loads already come with implicit acquire barrier so there's no need to
  // emit it again.
  bool HasLoadSemantics = isa<AtomicCmpXchgInst, AtomicRMWInst, LoadInst>(Inst);
  if (Subtarget->isV9() && HasLoadSemantics && isAcquireOrStronger(Ord))
    return Builder.CreateFence(AtomicOrdering::Acquire);

  // SC plain stores would need a trailing full barrier.
  if (isa<StoreInst>(Inst) && Ord == AtomicOrdering::SequentiallyConsistent)
    return Builder.CreateFence(Ord);
  return nullptr;
}
