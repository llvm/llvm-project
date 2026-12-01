// RUN: llvm-tblgen -gen-disassembler -I %p/../../../include %s | FileCheck %s --implicit-check-not="static DecodeStatus Decode"
// RUN: llvm-tblgen -gen-disassembler -specialize-decoders-per-bitwidth -I %p/../../../include %s | FileCheck %s --implicit-check-not="static DecodeStatus Decode"

include "llvm/Target/Target.td"

class MyReg<string n> : Register<n> {
  let Namespace = "MyTarget";
}

def X0 : MyReg<"x0">;
def X1 : MyReg<"x1">;
def Y0 : MyReg<"y0">;
def Y1 : MyReg<"y1">;

def HasModeY : Predicate<"Subtarget->hasModeY()">;
def ModeY : HwMode<[HasModeY]>;

def XRegs : RegisterClass<"MyTarget", [i32], 32, (add X0, X1)>;
def YRegs : RegisterClass<"MyTarget", [i64], 64, (add Y0, Y1)>;

def SingleX : RegisterClass<"MyTarget", [i32], 32, (add X0)> {
  let DecoderMethod = "DecodeSingleReg<0>";
}
def SingleY : RegisterClass<"MyTarget", [i64], 64, (add Y0)> {
  let DecoderMethod = "DecodeSingleReg<1>";
}

def EncodedOnlyRC : RegClassByHwMode<[DefaultMode, ModeY], [XRegs, YRegs]>;
def ZeroBitOnlyRC : RegClassByHwMode<[DefaultMode, ModeY], [SingleX, SingleY]>;
def BothRC : RegClassByHwMode<[DefaultMode, ModeY], [SingleX, SingleY]>;
def UnusedRC : RegClassByHwMode<[DefaultMode, ModeY], [XRegs, YRegs]>;
def CustomOpOnlyRC : RegClassByHwMode<[DefaultMode, ModeY], [XRegs, YRegs]>;
def CustomInstOnlyRC : RegClassByHwMode<[DefaultMode, ModeY], [XRegs, YRegs]>;
def CustomDirectRC : RegClassByHwMode<[DefaultMode, ModeY], [XRegs, YRegs]> {
  string DecoderMethod = "DecodeCustomDirect";
}

def BothRCOp : RegisterOperand<BothRC>;
def CustomOp : RegisterOperand<CustomOpOnlyRC> {
  let DecoderMethod = "DecodeCustomOperand";
}

def MyInstrInfo : InstrInfo;
def MyTarget : Target {
  let InstructionSet = MyInstrInfo;
}

/// Used with both encoded bits and bits<0>: emit both overloads.
// CHECK-LABEL: static DecodeStatus DecodeBothRCRegClassByHwMode(MCInst &Inst, unsigned Imm, uint64_t Addr, const MCDisassembler *Decoder) {
// CHECK-NEXT:    switch (Decoder->getSubtargetInfo().getHwMode(MCSubtargetInfo::HwMode_RegInfo)) {
// CHECK-NEXT:    case 0: // DefaultMode
// CHECK-NEXT:      return DecodeSingleReg<0>(Inst, Imm, Addr, Decoder);
// CHECK-NEXT:    case 1: // ModeY
// CHECK-NEXT:      return DecodeSingleReg<1>(Inst, Imm, Addr, Decoder);
// CHECK-NEXT:    default:
// CHECK-NEXT:      llvm_unreachable("no decoder for hwmode");
// CHECK-NEXT:    }
// CHECK-NEXT:  }
// CHECK-EMPTY:
// CHECK-NEXT:  static DecodeStatus DecodeBothRCRegClassByHwMode(MCInst &Inst, const MCDisassembler *Decoder) {
// CHECK-NEXT:    switch (Decoder->getSubtargetInfo().getHwMode(MCSubtargetInfo::HwMode_RegInfo)) {
// CHECK-NEXT:    case 0: // DefaultMode
// CHECK-NEXT:      return DecodeSingleReg<0>(Inst, Decoder);
// CHECK-NEXT:    case 1: // ModeY
// CHECK-NEXT:      return DecodeSingleReg<1>(Inst, Decoder);
// CHECK-NEXT:    default:
// CHECK-NEXT:      llvm_unreachable("no decoder for hwmode");
// CHECK-NEXT:    }
// CHECK-NEXT:  }

/// Only used with encoded bits: emit only the 4-argument overload.
// CHECK-LABEL: static DecodeStatus DecodeEncodedOnlyRCRegClassByHwMode(MCInst &Inst, unsigned Imm, uint64_t Addr, const MCDisassembler *Decoder) {
// CHECK-NEXT:    switch (Decoder->getSubtargetInfo().getHwMode(MCSubtargetInfo::HwMode_RegInfo)) {
// CHECK-NEXT:    case 0: // DefaultMode
// CHECK-NEXT:      return DecodeXRegsRegisterClass(Inst, Imm, Addr, Decoder);
// CHECK-NEXT:    case 1: // ModeY
// CHECK-NEXT:      return DecodeYRegsRegisterClass(Inst, Imm, Addr, Decoder);
// CHECK-NEXT:    default:
// CHECK-NEXT:      llvm_unreachable("no decoder for hwmode");
// CHECK-NEXT:    }
// CHECK-NEXT:  }

/// Only used with bits<0>: emit only the 2-argument overload.
// CHECK-LABEL: static DecodeStatus DecodeZeroBitOnlyRCRegClassByHwMode(MCInst &Inst, const MCDisassembler *Decoder) {
// CHECK-NEXT:    switch (Decoder->getSubtargetInfo().getHwMode(MCSubtargetInfo::HwMode_RegInfo)) {
// CHECK-NEXT:    case 0: // DefaultMode
// CHECK-NEXT:      return DecodeSingleReg<0>(Inst, Decoder);
// CHECK-NEXT:    case 1: // ModeY
// CHECK-NEXT:      return DecodeSingleReg<1>(Inst, Decoder);
// CHECK-NEXT:    default:
// CHECK-NEXT:      llvm_unreachable("no decoder for hwmode");
// CHECK-NEXT:    }
// CHECK-NEXT:  }

// CHECK-LABEL: decodeToMCInst(
// CHECK:       if (!Check(S, DecodeEncodedOnlyRCRegClassByHwMode(MI, tmp, Address, Decoder)))
// CHECK:       if (!Check(S, DecodeZeroBitOnlyRCRegClassByHwMode(MI, Decoder)))
// CHECK:       if (!Check(S, DecodeBothRCRegClassByHwMode(MI, tmp, Address, Decoder)))
// CHECK:       if (!Check(S, DecodeBothRCRegClassByHwMode(MI, Decoder)))
// CHECK:       if (!Check(S, DecodeCustomOperand(MI, tmp, Address, Decoder)))
// CHECK:       if (!Check(S, DecodeCustomInst(MI, insn, Address, Decoder)))
// CHECK:       if (!Check(S, DecodeCustomDirect(MI, tmp, Address, Decoder)))
// CHECK:       if (!Check(S, DecodeCustomDirect(MI, Decoder)))

class BaseInst<bits<4> opc> : Instruction {
  let Size = 2;
  let Namespace = "MyTarget";
  field bits<16> Inst;
  let Inst{15-12} = opc;
  let Inst{11-3} = 0;
}

def INST_ENCODED : BaseInst<0> {
  let OutOperandList = (outs EncodedOnlyRC:$dst);
  let InOperandList = (ins);
  bits<3> dst;
  let Inst{2-0} = dst;
}

def INST_ZEROBIT : BaseInst<1> {
  let OutOperandList = (outs ZeroBitOnlyRC:$dst);
  let InOperandList = (ins);
  bits<0> dst;
  let Inst{2-0} = 0;
}

def INST_BOTH_ENCODED : BaseInst<2> {
  let OutOperandList = (outs BothRC:$dst);
  let InOperandList = (ins);
  bits<3> dst;
  let Inst{2-0} = dst;
}

def INST_BOTH_ZEROBIT : BaseInst<3> {
  let OutOperandList = (outs BothRCOp:$dst);
  let InOperandList = (ins);
  bits<0> dst;
  let Inst{2-0} = 0;
}

def INST_CUSTOM_OP : BaseInst<4> {
  let OutOperandList = (outs CustomOp:$dst);
  let InOperandList = (ins);
  bits<3> dst;
  let Inst{2-0} = dst;
}

def INST_CUSTOM_INST : BaseInst<5> {
  let OutOperandList = (outs CustomInstOnlyRC:$dst);
  let InOperandList = (ins);
  let DecoderMethod = "DecodeCustomInst";
  bits<3> dst;
  let Inst{2-0} = dst;
}

def INST_CUSTOM_DIRECT_ENCODED : BaseInst<6> {
  let OutOperandList = (outs CustomDirectRC:$dst);
  let InOperandList = (ins);
  bits<3> dst;
  let Inst{2-0} = dst;
}

def INST_CUSTOM_DIRECT_ZEROBIT : BaseInst<7> {
  let OutOperandList = (outs CustomDirectRC:$dst);
  let InOperandList = (ins);
  bits<0> dst;
  let Inst{2-0} = 0;
}
