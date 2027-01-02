//=== SparcInstrUAOSA.td - UltraSPARC/Oracle SPARC Architecture extensions ===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file contains instruction formats, definitions and patterns needed for
// UA 2005, UA 2007, OSA 2011, OSA 2015 and OSA 2017 instructions, and the
// Fujitsu SPARC64 X extensions, on SPARC.
//===----------------------------------------------------------------------===//

class UA2005RegWin<string asmstr, bits<5> fcn>
    : F3_1<2, 0b110001, (outs), (ins), asmstr, []> {
  let rd = fcn;
  let rs1 = 0;
  let rs2 = 0;
}

// Convenience template for 4-operand instructions
class FourOp<string OpcStr, bits<6> op3val, bits<4> op5val,
        RegisterClass RC>
      : F3_4<op3val, op5val, (outs RC:$rd), (ins RC:$rs1, RC:$rs2, RC:$rs3),
        !strconcat(OpcStr, " $rs1, $rs2, $rs3, $rd")>;

/// F2_56 multiclass - Define a F2_5/F2_6 pattern in one shot.
multiclass F2_56<string OpcStr, bits<1> cc> {
  def rr  : F2_5<cc, (outs),
                 (ins cbtarget:$imm10, CCOp:$cond, IntRegs:$rs1, IntRegs:$rs2),
                 !strconcat(OpcStr, "$cond $rs1, $rs2, $imm10")>;
  def ri  : F2_6<cc, (outs),
                 (ins cbtarget:$imm10, CCOp:$cond, IntRegs:$rs1, simm5Op:$simm5),
                 !strconcat(OpcStr, "$cond $rs1, $simm5, $imm10")>;
}

// The function is kept in rs2.
class RevInst<bits<5> fcn, string OpcStr>
    : VISInstFormat<0b000011110, (outs I64Regs:$rd), (ins I64Regs:$rs1),
                    !strconcat(OpcStr, " $rs1, $rd")> {
  let rs2 = fcn;
}

// Misaligned loads and stores. The opm field gives the size of the access and
// the address is [rs1+rs2] or [rs1+simm10]. The ASI forms only take
// [rs1+rs2], with opmi set to use %asi.
class MisalignedRR<bits<6> op3val, bits<3> opm, bit opmi, dag outs, dag ins,
                   string asmstr>
    : F3<outs, ins, asmstr, []> {
  bits<5> rs2;

  let op         = 3;
  let op3        = op3val;

  let Inst{13}    = 0;
  let Inst{12-10} = opm;
  let Inst{9}     = opmi;
  let Inst{8-5}   = 0;
  let Inst{4-0}   = rs2;
}

class MisalignedRI<bits<6> op3val, bits<3> opm, dag outs, dag ins,
                   string asmstr>
    : F3<outs, ins, asmstr, []> {
  bits<10> simm10;

  let op         = 3;
  let op3        = op3val;

  let Inst{13}    = 1;
  let Inst{12-10} = opm;
  let Inst{9-0}   = simm10;
}

multiclass MisalignedLoad<string OpcStr, bits<3> opm, RegisterClass RC> {
  def rr  : MisalignedRR<0b110001, opm, 0, (outs RC:$rd),
                         (ins (MEMrr $rs1, $rs2):$addr),
                         !strconcat(OpcStr, " [$addr], $rd")>;
  def ri  : MisalignedRI<0b110001, opm, (outs RC:$rd),
                         (ins (MEMri10 $rs1, $simm10):$addr),
                         !strconcat(OpcStr, " [$addr], $rd")>;
  let Uses = [ASR3] in
  def Arr : MisalignedRR<0b110001, opm, 1, (outs RC:$rd),
                         (ins (MEMrr $rs1, $rs2):$addr),
                         !strconcat(OpcStr, "a [$addr] %asi, $rd")>;
}

multiclass MisalignedStore<string OpcStr, bits<3> opm, RegisterClass RC> {
  def rr  : MisalignedRR<0b110101, opm, 0, (outs),
                         (ins RC:$rd, (MEMrr $rs1, $rs2):$addr),
                         !strconcat(OpcStr, " $rd, [$addr]")>;
  def ri  : MisalignedRI<0b110101, opm, (outs),
                         (ins RC:$rd, (MEMri10 $rs1, $simm10):$addr),
                         !strconcat(OpcStr, " $rd, [$addr]")>;
  let Uses = [ASR3] in
  def Arr : MisalignedRR<0b110101, opm, 1, (outs),
                         (ins RC:$rd, (MEMrr $rs1, $rs2):$addr),
                         !strconcat(OpcStr, "a $rd, [$addr] %asi")>;
}

// Partitioned compares with a shifted result. rs2 can only be %f48-%f62, the
// 2-bit immediate is kept in bits 4 and 0 of the rs2 field.
class FPCmpShl<bits<9> opfval, string OpcStr>
    : F3<(outs I64Regs:$rd), (ins DFPRegs:$rs1, DFPRegsHigh8:$rs2, uimm2Op:$imm2),
         !strconcat(OpcStr, " $rs1, $rs2, $imm2, $rd"), []> {
  bits<5> rs2;
  bits<2> imm2;

  let op         = 2;
  let op3        = 0b110110;

  let Inst{13-5} = opfval;
  let Inst{4}    = imm2{1};
  let Inst{3-1}  = rs2{3-1};
  let Inst{0}    = imm2{0};
}

// Oracle Number instructions. The registers are multiples of 8 and the
// function is kept in bits 2-1 of the rd field.
class ONInst<bits<2> fcn, string OpcStr>
    : VISInstFormat<0b000010101, (outs DFPRegsMul8:$rd),
                    (ins DFPRegsMul8:$rs1, DFPRegsMul8:$rs2),
                    !strconcat(OpcStr, " $rs1, $rs2, $rd")> {
  let Inst{27-26} = fcn;
}

// UltraSPARC Architecture 2005 Instructions
let Predicates = [HasUA2005] in {
let hasSideEffects = 1 in {
def ALLCLEAN : UA2005RegWin<"allclean", 0b00010>;
def INVALW   : UA2005RegWin<"invalw", 0b00101>;
def NORMALW  : UA2005RegWin<"normalw", 0b00100>;
def OTHERW   : UA2005RegWin<"otherw", 0b00011>;
}
} // Predicates = [HasUA2005]

// UltraSPARC Architecture 2007 Instructions
let Predicates = [HasUA2007], Uses = [FSR], mayRaiseFPException = 1 in {
def FMADDS : FourOp<"fmadds", 0b110111, 0b0001, FPRegs>;
def FMADDD : FourOp<"fmaddd", 0b110111, 0b0010, DFPRegs>;
def FMSUBS : FourOp<"fmsubs", 0b110111, 0b0101, FPRegs>;
def FMSUBD : FourOp<"fmsubd", 0b110111, 0b0110, DFPRegs>;

def FNMADDS : FourOp<"fnmadds", 0b110111, 0b1101, FPRegs>;
def FNMADDD : FourOp<"fnmaddd", 0b110111, 0b1110, DFPRegs>;
def FNMSUBS : FourOp<"fnmsubs", 0b110111, 0b1001, FPRegs>;
def FNMSUBD : FourOp<"fnmsubd", 0b110111, 0b1010, DFPRegs>;
} // Predicates = [HasUA2007], Uses = [FSR], mayRaiseFPException = 1

// Oracle SPARC Architecture 2011 Instructions
let Predicates = [HasOSA2011] in {
let isBranch = 1, isTerminator = 1, hasDelaySlot = 0 in {
defm CWBCOND : F2_56<"cwb", 0>;
defm CXBCOND : F2_56<"cxb", 1>;
}

} // Predicates = [HasOSA2011]

// Integer multiply-add instructions
let Predicates = [HasIMA] in {
def FPMADDX   : FourOp<"fpmaddx", 0b110111, 0b0000, DFPRegs>;
def FPMADDXHI : FourOp<"fpmaddxhi", 0b110111, 0b0100, DFPRegs>;
} // Predicates = [HasIMA]

// Fujitsu SPARC64 X unfused multiply-add instructions
let Predicates = [HasFJFMAU], Uses = [FSR], mayRaiseFPException = 1 in {
def FUMADDS  : FourOp<"fumadds", 0b111111, 0b0001, FPRegs>;
def FUMADDD  : FourOp<"fumaddd", 0b111111, 0b0010, DFPRegs>;
def FUMSUBS  : FourOp<"fumsubs", 0b111111, 0b0101, FPRegs>;
def FUMSUBD  : FourOp<"fumsubd", 0b111111, 0b0110, DFPRegs>;
def FNUMSUBS : FourOp<"fnumsubs", 0b111111, 0b1001, FPRegs>;
def FNUMSUBD : FourOp<"fnumsubd", 0b111111, 0b1010, DFPRegs>;
def FNUMADDS : FourOp<"fnumadds", 0b111111, 0b1101, FPRegs>;
def FNUMADDD : FourOp<"fnumaddd", 0b111111, 0b1110, DFPRegs>;
} // Predicates = [HasFJFMAU], Uses = [FSR], mayRaiseFPException = 1

// Oracle SPARC Architecture 2017 Instructions
let Predicates = [HasOSA2017] in {
def FPSLL64X : VISInst<0b100000110, "fpsll64x">;
def FPSRA64X : VISInst<0b100001111, "fpsra64x">;
def FPSRL64X : VISInst<0b100000111, "fpsrl64x">;

def REVBITSB  : RevInst<0, "revbitsb">;
def REVBYTESH : RevInst<1, "revbytesh">;
def REVBYTESW : RevInst<2, "revbytesw">;
def REVBYTESX : RevInst<3, "revbytesx">;
} // Predicates = [HasOSA2017]

// Misaligned loads and stores. These reuse the V8 coprocessor opcodes for
// ld %csr and st %csr.
let Predicates = [HasOSA2017], DecoderNamespace = "SparcV9" in {
let mayLoad = 1 in {
defm LDMSH : MisalignedLoad<"ldmsh", 0b000, I64Regs>;
defm LDMUH : MisalignedLoad<"ldmuh", 0b001, I64Regs>;
defm LDMSW : MisalignedLoad<"ldmsw", 0b010, I64Regs>;
defm LDMUW : MisalignedLoad<"ldmuw", 0b011, I64Regs>;
defm LDMX  : MisalignedLoad<"ldmx", 0b101, I64Regs>;
defm LDMFS : MisalignedLoad<"ldmfs", 0b110, FPRegs>;
defm LDMFD : MisalignedLoad<"ldmfd", 0b111, DFPRegs>;
}
let mayStore = 1 in {
defm STMH  : MisalignedStore<"stmh", 0b001, I64Regs>;
defm STMW  : MisalignedStore<"stmw", 0b011, I64Regs>;
defm STMX  : MisalignedStore<"stmx", 0b101, I64Regs>;
defm STMFS : MisalignedStore<"stmfs", 0b110, FPRegs>;
defm STMFD : MisalignedStore<"stmfd", 0b111, DFPRegs>;
}
} // Predicates = [HasOSA2017], DecoderNamespace = "SparcV9"

let Predicates = [HasDICTUNP] in
def DICTUNPACK : VISInstFormat<0b000011100, (outs DFPRegs:$rd),
                               (ins DFPRegs:$rs1, uimm5Op:$rs2),
                               "dictunpack $rs1, $rs2, $rd">;

// Partitioned compares with a shifted result.
let Predicates = [HasFPCMPSHL] in {
def FPCMPULE8SHL  : FPCmpShl<0b110010000, "fpcmpule8shl">;
def FPCMPUGT8SHL  : FPCmpShl<0b110010001, "fpcmpugt8shl">;
def FPCMPEQ8SHL   : FPCmpShl<0b110010010, "fpcmpeq8shl">;
def FPCMPNE8SHL   : FPCmpShl<0b110010011, "fpcmpne8shl">;
def FPCMPULE16SHL : FPCmpShl<0b110010100, "fpcmpule16shl">;
def FPCMPUGT16SHL : FPCmpShl<0b110010101, "fpcmpugt16shl">;
def FPCMPEQ16SHL  : FPCmpShl<0b110010110, "fpcmpeq16shl">;
def FPCMPNE16SHL  : FPCmpShl<0b110010111, "fpcmpne16shl">;
def FPCMPULE32SHL : FPCmpShl<0b110011000, "fpcmpule32shl">;
def FPCMPUGT32SHL : FPCmpShl<0b110011001, "fpcmpugt32shl">;
def FPCMPEQ32SHL  : FPCmpShl<0b110011010, "fpcmpeq32shl">;
def FPCMPNE32SHL  : FPCmpShl<0b110011011, "fpcmpne32shl">;
def FPCMPDE8SHL   : FPCmpShl<0b001000101, "fpcmpde8shl">;
def FPCMPDE16SHL  : FPCmpShl<0b001000111, "fpcmpde16shl">;
def FPCMPDE32SHL  : FPCmpShl<0b001001010, "fpcmpde32shl">;
def FPCMPUR8SHL   : FPCmpShl<0b110011100, "fpcmpur8shl">;
def FPCMPUR16SHL  : FPCmpShl<0b110011101, "fpcmpur16shl">;
def FPCMPUR32SHL  : FPCmpShl<0b110011110, "fpcmpur32shl">;
} // Predicates = [HasFPCMPSHL]

// Oracle Number instructions.
let Predicates = [HasONADDSUB] in {
def ONADD : ONInst<0, "onadd">;
def ONSUB : ONInst<1, "onsub">;
}
let Predicates = [HasONMUL] in
def ONMUL : ONInst<2, "onmul">;
let Predicates = [HasONDIV] in
def ONDIV : ONInst<3, "ondiv">;

// Run-length encoded burst and length.
let Predicates = [HasRLE] in {
def RLE_BURST : VISInstFormat<0b000110000, (outs I64Regs:$rd),
                              (ins I64Regs:$rs1, I64Regs:$rs2),
                              "rle_burst $rs1, $rs2, $rd">;
let rs1 = 0 in
def RLE_LENGTH : VISInstFormat<0b000110010, (outs I64Regs:$rd),
                               (ins I64Regs:$rs2), "rle_length $rs2, $rd">;
} // Predicates = [HasRLE]

// UA2007 instruction patterns.
let Predicates = [HasUA2007] in {
def : Pat<(f32 (any_fma f32:$rs1, f32:$rs2, f32:$add)), (FMADDS $rs1, $rs2, $add)>;
def : Pat<(f64 (any_fma f64:$rs1, f64:$rs2, f64:$add)), (FMADDD $rs1, $rs2, $add)>;
def : Pat<(f32 (any_fma f32:$rs1, f32:$rs2, (fneg f32:$sub))), (FMSUBS $rs1, $rs2, $sub)>;
def : Pat<(f64 (any_fma f64:$rs1, f64:$rs2, (fneg f64:$sub))), (FMSUBD $rs1, $rs2, $sub)>;
def : Pat<(f32 (fneg (any_fma f32:$rs1, f32:$rs2, f32:$add))), (FNMADDS $rs1, $rs2, $add)>;
def : Pat<(f64 (fneg (any_fma f64:$rs1, f64:$rs2, f64:$add))), (FNMADDD $rs1, $rs2, $add)>;
def : Pat<(f32 (fneg (any_fma f32:$rs1, f32:$rs2, (fneg f32:$sub)))), (FNMSUBS $rs1, $rs2, $sub)>;
def : Pat<(f64 (fneg (any_fma f64:$rs1, f64:$rs2, (fneg f64:$sub)))), (FNMSUBD $rs1, $rs2, $sub)>;
} // Predicates = [HasUA2007]

// OSA2011 instruction patterns.
let Predicates = [HasOSA2011] in {
def : Pat<(SPcwbcond bb:$imm10, imm:$cond, i32:$rs1, (i32 simm5:$simm5)), (CWBCONDri $imm10, imm:$cond, $rs1, simm5:$simm5)>;
def : Pat<(SPcxbcond bb:$imm10, imm:$cond, i64:$rs1, (i64 simm5:$simm5)), (CXBCONDri $imm10, imm:$cond, $rs1, simm5:$simm5)>;
def : Pat<(SPcwbcond bb:$imm10, imm:$cond, i32:$rs1, i32:$rs2), (CWBCONDrr $imm10, imm:$cond, $rs1, $rs2)>;
def : Pat<(SPcxbcond bb:$imm10, imm:$cond, i64:$rs1, i64:$rs2), (CXBCONDrr $imm10, imm:$cond, $rs1, $rs2)>;
} // Predicates = [HasOSA2011]
