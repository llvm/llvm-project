//===-- MipsInstrFPU.td - Mips FPU Instruction Information -*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file describes the Mips FPU instruction set.
//
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// Floating Point Instructions
// ------------------------
// * 64bit fp:
//    - 32 64-bit registers (default mode)
//    - 16 even 32-bit registers (32-bit compatible mode) for
//      single and double access.
// * 32bit fp:
//    - 16 even 32-bit registers - single and double (aliased)
//    - 32 32-bit registers (within single-only mode)
//===----------------------------------------------------------------------===//

// Floating Point Compare and Branch
def SDT_MipsFPBrcond : SDTypeProfile<0, 3, [SDTCisInt<0>,
                                            SDTCisVT<1, i32>,
                                            SDTCisVT<2, OtherVT>]>;
def SDT_MipsFPCmp : SDTypeProfile<0, 3, [SDTCisSameAs<0, 1>, SDTCisFP<1>,
                                         SDTCisVT<2, i32>]>;
def SDT_MipsCMovFP : SDTypeProfile<1, 3, [SDTCisSameAs<0, 1>, SDTCisVT<2, i32>,
                                          SDTCisSameAs<1, 3>]>;
def SDT_MipsTruncIntFP : SDTypeProfile<1, 1, [SDTCisFP<0>, SDTCisFP<1>]>;
def SDT_MipsBuildPairF64 : SDTypeProfile<1, 2, [SDTCisVT<0, f64>,
                                                SDTCisVT<1, i32>,
                                                SDTCisSameAs<1, 2>]>;
def SDT_MipsExtractElementF64 : SDTypeProfile<1, 2, [SDTCisVT<0, i32>,
                                                     SDTCisVT<1, f64>,
                                                     SDTCisVT<2, i32>]>;
def SDT_MipsLoadF64Halves : SDTypeProfile<1, 2, [SDTCisVT<0, f64>,
                                                 SDTCisPtrTy<1>,
                                                 SDTCisSameAs<1, 2>]>;
def SDT_MipsStoreF64Halves : SDTypeProfile<0, 3, [SDTCisVT<0, f64>,
                                                  SDTCisPtrTy<1>,
                                                  SDTCisSameAs<1, 2>]>;

def SDT_MipsMTC1_D64 : SDTypeProfile<1, 1, [SDTCisVT<0, f64>,
                                            SDTCisVT<1, i32>]>;

// Floating Point Compare
def MipsFPCmp : SDNode<"MipsISD::FPCmp", SDT_MipsFPCmp, [SDNPOutGlue]>;
def MipsStrictFPCmp : SDNode<"MipsISD::STRICT_FPCmp", SDT_MipsFPCmp,
                             [SDNPHasChain, SDNPOutGlue]> {
  let IsStrictFP = true;
}
def MipsAnyFPCmp : PatFrags<(ops node:$lhs, node:$rhs, node:$cond),
                            [(MipsStrictFPCmp node:$lhs, node:$rhs, node:$cond),
                             (MipsFPCmp node:$lhs, node:$rhs, node:$cond)]>;

// Floating Point Conditional Moves
def MipsCMovFP_T : SDNode<"MipsISD::CMovFP_T", SDT_MipsCMovFP, [SDNPInGlue]>;
def MipsCMovFP_F : SDNode<"MipsISD::CMovFP_F", SDT_MipsCMovFP, [SDNPInGlue]>;

// Floating Point Branch Conditional
def MipsFPBrcond : SDNode<"MipsISD::FPBrcond", SDT_MipsFPBrcond,
                          [SDNPHasChain, SDNPOptInGlue]>;

// FP-to-int truncation node.
def MipsTruncIntFP : SDNode<"MipsISD::TruncIntFP", SDT_MipsTruncIntFP>;
def MipsStrictTruncIntFP : SDNode<"MipsISD::STRICT_TruncIntFP",
                                  SDT_MipsTruncIntFP, [SDNPHasChain]> {
  let IsStrictFP = true;
}
def MipsAnyTruncIntFP : PatFrags<(ops node:$src),
                                 [(MipsStrictTruncIntFP node:$src),
                                  (MipsTruncIntFP node:$src)]>;

def MipsBuildPairF64 : SDNode<"MipsISD::BuildPairF64", SDT_MipsBuildPairF64>;
def : GINodeEquiv<G_MERGE_VALUES, MipsBuildPairF64>;
def MipsExtractElementF64 : SDNode<"MipsISD::ExtractElementF64",
                                   SDT_MipsExtractElementF64>;

// Load and store an f64 as two words in an FPR pair, given the address of the
// word at the lower address and of the word at the higher address.
def MipsLoadF64Halves : SDNode<"MipsISD::LoadF64Halves", SDT_MipsLoadF64Halves,
                               [SDNPHasChain, SDNPMayLoad, SDNPMemOperand]>;
def MipsStoreF64Halves : SDNode<"MipsISD::StoreF64Halves",
                                SDT_MipsStoreF64Halves,
                                [SDNPHasChain, SDNPMayStore, SDNPMemOperand]>;

// Node used to generate an MTC1 i32 to f64 instruction
def MipsMTC1_D64 : SDNode<"MipsISD::MTC1_D64", SDT_MipsMTC1_D64>;


// Operand for printing out a condition code.
let PrintMethod = "printFCCOperand", DecoderMethod = "DecodeCondCode" in
  def condcode : Operand<i32>;

//===----------------------------------------------------------------------===//
// Feature predicates.
//===----------------------------------------------------------------------===//

def IsFP64bit        : Predicate<"Subtarget->isFP64bit()">,
                       AssemblerPredicate<(all_of FeatureFP64Bit)>;
def NotFP64bit       : Predicate<"!Subtarget->isFP64bit()">,
                       AssemblerPredicate<(none_of FeatureFP64Bit)>;
def IsSingleFloat    : Predicate<"Subtarget->isSingleFloat()">,
                       AssemblerPredicate<(all_of FeatureSingleFloat)>;
def IsNotSingleFloat : Predicate<"!Subtarget->isSingleFloat()">,
                       AssemblerPredicate<(none_of FeatureSingleFloat)>;
def IsNotSoftFloat   : Predicate<"!Subtarget->useSoftFloat()">,
                       AssemblerPredicate<(none_of FeatureSoftFloat)>;
def HasMips3D        : Predicate<"Subtarget->has3D()">,
                       AssemblerPredicate<(all_of FeatureMips3D)>;

//===----------------------------------------------------------------------===//
// Mips FGR size adjectives.
// They are mutually exclusive.
//===----------------------------------------------------------------------===//

class FGR_32 { list<Predicate> FGRPredicates = [NotFP64bit, IsNotSingleFloat]; }
class FGR_64 { list<Predicate> FGRPredicates = [IsFP64bit, IsNotSingleFloat]; }
class HARDFLOAT { list<Predicate> HardFloatPredicate = [IsNotSoftFloat]; }

//===----------------------------------------------------------------------===//

// FP immediate patterns.
def fpimm0 : PatLeaf<(fpimm), [{
  return N->isPosZero();
}]>;

def fpimm0neg : PatLeaf<(fpimm), [{
  return N->isNegZero();
}]>;

//===----------------------------------------------------------------------===//
// Instruction Class Templates
//
// A set of multiclasses is used to address the register usage.
//
// S32 - single precision in 16 32bit even fp registers
//       single precision in 32 32bit fp registers in SingleOnly mode
// S64 - single precision in 32 64bit fp registers (In64BitMode)
// D32 - double precision in 16 32bit even fp registers
// D64 - double precision in 32 64bit fp registers (In64BitMode)
//
// Only S32 and D32 are supported right now.
//===----------------------------------------------------------------------===//
class ADDS_FT<string opstr, RegisterOperand RC, bit IsComm,
              SDPatternOperator OpNode= null_frag> :
  InstSE<(outs RC:$fd), (ins RC:$fs, RC:$ft),
         !strconcat(opstr, "\t$fd, $fs, $ft"),
         [(set RC:$fd, (OpNode RC:$fs, RC:$ft))], FrmFR, opstr>,
  HARDFLOAT {
  let isCommutable = IsComm;
}

multiclass ADDS_M<string opstr, bit IsComm,
                  SDPatternOperator OpNode = null_frag> {
  def _D32 : MMRel, ADDS_FT<opstr, AFGR64Opnd, IsComm, OpNode>, FGR_32;
  def _D64 : ADDS_FT<opstr, FGR64Opnd, IsComm, OpNode>, FGR_64 {
    string DecoderNamespace = "MipsFP64";
  }
}

class ABSS_FT_PatFrag<SDPatternOperator OpNode>:
  PatFrag<(ops node:$fs), (OpNode node:$fs),
          [{ return Subtarget->inAbs2008Mode() || N->getFlags().hasNoNaNs(); }]>;
class ABSS_FT<string opstr, RegisterOperand DstRC, RegisterOperand SrcRC,
              SDPatternOperator OpNode= null_frag> :
  InstSE<(outs DstRC:$fd), (ins SrcRC:$fs), !strconcat(opstr, "\t$fd, $fs"),
         [(set DstRC:$fd, (OpNode SrcRC:$fs))], FrmFR, opstr>,
  HARDFLOAT,
  NeverHasSideEffects;

class CVT_PS_S_FT<string opstr, RegisterOperand DstRC, RegisterOperand SrcRC,
                  bit IsComm,
                  SDPatternOperator OpNode = null_frag> :
  InstSE<(outs DstRC:$fd), (ins SrcRC:$fs, SrcRC:$ft),
         !strconcat(opstr, "\t$fd, $fs, $ft"),
         [(set DstRC:$fd, (OpNode SrcRC:$fs, SrcRC:$ft))], FrmFR, opstr>,
  HARDFLOAT {
  let isCommutable = IsComm;
}

multiclass ABSS_M<string opstr,
                  SDPatternOperator OpNode= null_frag> {
  def _D32 : MMRel, ABSS_FT<opstr, AFGR64Opnd, AFGR64Opnd, OpNode>,
             FGR_32;
  def _D64 : StdMMR6Rel, ABSS_FT<opstr, FGR64Opnd, FGR64Opnd, OpNode>,
             FGR_64 {
    string DecoderNamespace = "MipsFP64";
  }
}

multiclass ROUND_M<string opstr> {
  def _D32 : MMRel, ABSS_FT<opstr, FGR32Opnd, AFGR64Opnd>, FGR_32;
  def _D64 : StdMMR6Rel, ABSS_FT<opstr, FGR32Opnd, FGR64Opnd>, FGR_64 {
    let DecoderNamespace = "MipsFP64";
  }
}

class MFC1_FT<string opstr, RegisterOperand DstRC, RegisterOperand SrcRC,
              SDPatternOperator OpNode= null_frag> :
  InstSE<(outs DstRC:$rt), (ins SrcRC:$fs), !strconcat(opstr, "\t$rt, $fs"),
         [(set DstRC:$rt, (OpNode SrcRC:$fs))], FrmFR, opstr>, HARDFLOAT {
  let isMoveReg = 1;
  let isCopMove = 1;
}

class MTC1_FT<string opstr, RegisterOperand DstRC, RegisterOperand SrcRC,
              SDPatternOperator OpNode= null_frag> :
  InstSE<(outs DstRC:$fs), (ins SrcRC:$rt), !strconcat(opstr, "\t$rt, $fs"),
         [(set DstRC:$fs, (OpNode SrcRC:$rt))], FrmFR, opstr>, HARDFLOAT {
  let isMoveReg = 1;
  let isCopMove = 1;
}

class MTC1_64_FT<string opstr, RegisterOperand DstRC, RegisterOperand SrcRC> :
  InstSE<(outs DstRC:$fs), (ins DstRC:$fs_in, SrcRC:$rt),
         !strconcat(opstr, "\t$rt, $fs"), [], FrmFR, opstr>, HARDFLOAT {
  // $fs_in is part of a white lie to work around a widespread bug in the FPU
  // implementation. See expandBuildPairF64 for details.
  let Constraints = "$fs = $fs_in";
}

// Doubleword transfers encode all 32 FPR numbers, including odd ones when
// the selected register model otherwise uses paired single registers.
def AFGR64MemOpnd : RegisterOperand<AFGR64> {
  let ParserMatchClass = AFGR64AsmOperand;
  let DecoderMethod = "DecodeFGR64RegisterClass";
}

class LW_FT<string opstr, RegisterOperand RC, DAGOperand MO,
            SDPatternOperator OpNode = null_frag> :
  InstSE<(outs RC:$rt), (ins MemBase:$base, MO:$offset),
         !strconcat(opstr, "\t$rt, ${offset}(${base})"),
         [(set RC:$rt, (OpNode (addrDefault MemBase:$base, iPTR:$offset)))],
         FrmFI, opstr>,
  HARDFLOAT {
  let mayLoad = 1;
}

class SW_FT<string opstr, RegisterOperand RC, DAGOperand MO,
            SDPatternOperator OpNode = null_frag> :
  InstSE<(outs), (ins RC:$rt, MemBase:$base, MO:$offset),
         !strconcat(opstr, "\t$rt, ${offset}(${base})"),
         [(OpNode RC:$rt, (addrDefault MemBase:$base, iPTR:$offset))],
         FrmFI, opstr>, HARDFLOAT {
  let mayStore = 1;
}

class MADDS_FT<string opstr, RegisterOperand RC,
               SDPatternOperator OpNode = null_frag> :
  InstSE<(outs RC:$fd), (ins RC:$fr, RC:$fs, RC:$ft),
         !strconcat(opstr, "\t$fd, $fr, $fs, $ft"),
         [(set RC:$fd, (OpNode (any_fmul RC:$fs, RC:$ft), RC:$fr))],
         FrmFR, opstr>, HARDFLOAT;

class NMADDS_FT_PatFrag<SDPatternOperator OpNode> :
  PatFrag<(ops node:$fr, node:$fs, node:$ft),
          (any_fsub fpimm0, (OpNode (any_fmul node:$fs, node:$ft), node:$fr)),
          [{ return N->getFlags().hasNoNaNs(); }]>;
class NMADDS_FT<string opstr, RegisterOperand RC,
                SDPatternOperator OpNode = null_frag> :
  InstSE<(outs RC:$fd), (ins RC:$fr, RC:$fs, RC:$ft),
         !strconcat(opstr, "\t$fd, $fr, $fs, $ft"),
         [(set RC:$fd, (any_fsub fpimm0, (OpNode (any_fmul RC:$fs, RC:$ft), RC:$fr)))],
         FrmFR, opstr>, HARDFLOAT;

class LWXC1_FT<string opstr, RegisterOperand DRC,
               SDPatternOperator OpNode = null_frag> :
  InstSE<(outs DRC:$fd), (ins PtrRC:$base, PtrRC:$index),
         !strconcat(opstr, "\t$fd, ${index}(${base})"),
         [(set DRC:$fd, (OpNode (add iPTR:$base, iPTR:$index)))],
         FrmFI, opstr>, HARDFLOAT {
  let AddedComplexity = 20;
}

class SWXC1_FT<string opstr, RegisterOperand DRC,
               SDPatternOperator OpNode = null_frag> :
  InstSE<(outs), (ins DRC:$fs, PtrRC:$base, PtrRC:$index),
         !strconcat(opstr, "\t$fs, ${index}(${base})"),
         [(OpNode DRC:$fs, (add iPTR:$base, iPTR:$index))],
         FrmFI, opstr>, HARDFLOAT {
  let AddedComplexity = 20;
}

class BC1F_FT<string opstr, DAGOperand opnd,
              SDPatternOperator Op = null_frag> :
  InstSE<(outs), (ins FCCRegsOpnd:$fcc, opnd:$offset),
         !strconcat(opstr, "\t$fcc, $offset"),
         [(MipsFPBrcond Op, FCCRegsOpnd:$fcc, bb:$offset)],
         FrmFI, opstr>, HARDFLOAT {
  let isBranch = 1;
  let isTerminator = 1;
  let hasDelaySlot = 1;
  let Defs = [R1];
  let hasFCCRegOperand = 1;
}

class BC1XL_FT<string opstr, DAGOperand opnd> :
  InstSE<(outs), (ins FCCRegsOpnd:$fcc, opnd:$offset),
         !strconcat(opstr, "\t$fcc, $offset"), [],
         FrmFI, opstr>, HARDFLOAT {
  let isBranch = 1;
  let isTerminator = 1;
  let hasDelaySlot = 1;
  let Defs = [R1];
  let hasFCCRegOperand = 1;
}

class CEQS_FT<string typestr, RegisterClass RC,
              SDPatternOperator OpNode = null_frag>  :
  InstSE<(outs), (ins RC:$fs, RC:$ft, condcode:$cond),
         !strconcat("c.$cond.", typestr, "\t$fs, $ft"),
         [(OpNode RC:$fs, RC:$ft, imm:$cond)], FrmFR,
         !strconcat("c.$cond.", typestr)>, HARDFLOAT {
  let Defs = [FCC0];
  let isCodeGenOnly = 1;
  let hasFCCRegOperand = 1;
  // All conditions signal invalid on a signaling NaN, and those with cond<3>
  // set also signal on a quiet NaN.
  let mayRaiseFPException = 1;
}


// Note: MIPS-IV introduced $fcc1-$fcc7 and renamed FCSR31[23] $fcc0. Rather
//       duplicating the instruction definition for MIPS1 - MIPS3, we expand
//       c.cond.ft if necessary, and reject it after constructing the
//       instruction if the ISA doesn't support it.
class C_COND_FT<string CondStr, string Typestr, RegisterOperand RC>  :
   InstSE<(outs FCCRegsOpnd:$fcc), (ins RC:$fs, RC:$ft),
          !strconcat("c.", CondStr, ".", Typestr, "\t$fcc, $fs, $ft"), [],
          FrmFR>, HARDFLOAT {
  let isCompare = 1;
  let hasFCCRegOperand = 1;
}

multiclass C_COND_M<string TypeStr, RegisterOperand RC, bits<5> fmt> {
  def C_F_#NAME : MMRel, C_COND_FT<"f", TypeStr, RC>,
                  C_COND_FM<fmt, 0> {
    let BaseOpcode = "c.f."#NAME;
    let isCommutable = 1;
  }
  def C_EQ_#NAME : MMRel, C_COND_FT<"eq", TypeStr, RC>,
                   C_COND_FM<fmt, 2> {
    let BaseOpcode = "c.eq."#NAME;
    let isCommutable = 1;
  }
  def C_OLT_#NAME : MMRel, C_COND_FT<"olt", TypeStr, RC>,
                    C_COND_FM<fmt, 4> {
    let BaseOpcode = "c.olt."#NAME;
  }
  def C_OLE_#NAME : MMRel, C_COND_FT<"ole", TypeStr, RC>,
                    C_COND_FM<fmt, 6> {
    let BaseOpcode = "c.ole."#NAME;
  }
}

multiclass C_COND_NOTR5900_M<string TypeStr, RegisterOperand RC, bits<5> fmt> {
  def C_UN_#NAME : MMRel, C_COND_FT<"un", TypeStr, RC>,
                   C_COND_FM<fmt, 1> {
    let BaseOpcode = "c.un."#NAME;
    let isCommutable = 1;
  }
  def C_UEQ_#NAME : MMRel, C_COND_FT<"ueq", TypeStr, RC>,
                    C_COND_FM<fmt, 3> {
    let BaseOpcode = "c.ueq."#NAME;
    let isCommutable = 1;
  }
  def C_ULT_#NAME : MMRel, C_COND_FT<"ult", TypeStr, RC>,
                    C_COND_FM<fmt, 5> {
    let BaseOpcode = "c.ult."#NAME;
  }
  def C_ULE_#NAME : MMRel, C_COND_FT<"ule", TypeStr, RC>,
                     C_COND_FM<fmt, 7> {
    let BaseOpcode = "c.ule."#NAME;
  }
  let mayRaiseFPException = 1 in {
    def C_SF_#NAME : MMRel, C_COND_FT<"sf", TypeStr, RC>,
                     C_COND_FM<fmt, 8> {
      let BaseOpcode = "c.sf."#NAME;
      let isCommutable = 1;
      let mayRaiseFPException = 1;
    }
    def C_NGLE_#NAME : MMRel, C_COND_FT<"ngle", TypeStr, RC>,
                       C_COND_FM<fmt, 9> {
      let BaseOpcode = "c.ngle."#NAME;
      let mayRaiseFPException = 1;
    }
    def C_SEQ_#NAME : MMRel, C_COND_FT<"seq", TypeStr, RC>,
                      C_COND_FM<fmt, 10> {
      let BaseOpcode = "c.seq."#NAME;
      let isCommutable = 1;
      let mayRaiseFPException = 1;
    }
    def C_NGL_#NAME : MMRel, C_COND_FT<"ngl", TypeStr, RC>,
                      C_COND_FM<fmt, 11> {
      let BaseOpcode = "c.ngl."#NAME;
      let mayRaiseFPException = 1;
    }
    def C_LT_#NAME : MMRel, C_COND_FT<"lt", TypeStr, RC>,
                     C_COND_FM<fmt, 12> {
      let BaseOpcode = "c.lt."#NAME;
      let mayRaiseFPException = 1;
    }
    def C_NGE_#NAME : MMRel, C_COND_FT<"nge", TypeStr, RC>,
                      C_COND_FM<fmt, 13> {
      let BaseOpcode = "c.nge."#NAME;
      let mayRaiseFPException = 1;
    }
    def C_LE_#NAME : MMRel, C_COND_FT<"le", TypeStr, RC>,
                     C_COND_FM<fmt, 14> {
      let BaseOpcode = "c.le."#NAME;
      let mayRaiseFPException = 1;
    }
    def C_NGT_#NAME : MMRel, C_COND_FT<"ngt", TypeStr, RC>,
                      C_COND_FM<fmt, 15> {
      let BaseOpcode = "c.ngt."#NAME;
      let mayRaiseFPException = 1;
    }
  }
}

let AdditionalPredicates = [NotInMicroMips] in {
defm S : C_COND_M<"s", FGR32Opnd, 16>, ISA_MIPS1_NOT_32R6_64R6;
defm S : C_COND_NOTR5900_M<"s", FGR32Opnd, 16>,
         ISA_MIPS1_NOT_32R6_64R6_R5900;
defm D32 : C_COND_M<"d", AFGR64Opnd, 17>, ISA_MIPS1_NOT_32R6_64R6,
           FGR_32;
defm D32 : C_COND_NOTR5900_M<"d", AFGR64Opnd, 17>,
           ISA_MIPS1_NOT_32R6_64R6, FGR_32;
let DecoderNamespace = "MipsFP64" in {
defm D64 : C_COND_M<"d", FGR64Opnd, 17>, ISA_MIPS1_NOT_32R6_64R6,
           FGR_64;
defm D64 : C_COND_NOTR5900_M<"d", FGR64Opnd, 17>,
           ISA_MIPS1_NOT_32R6_64R6, FGR_64;
}
}
//===----------------------------------------------------------------------===//
// Floating Point Instructions
//===----------------------------------------------------------------------===//
let AdditionalPredicates = [NotInMicroMips], mayRaiseFPException = 1 in {
  def ROUND_W_S : MMRel, StdMMR6Rel,
                  ABSS_FT<"round.w.s", FGR32Opnd, FGR32Opnd>,
                  ABSS_FM<0xc, 16>, ISA_MIPS2_NOT_R5900;
  defm ROUND_W  : ROUND_M<"round.w.d">, ABSS_FM<0xc, 17>, ISA_MIPS2;
  def TRUNC_W_S : MMRel, StdMMR6Rel,
                  ABSS_FT<"trunc.w.s", FGR32Opnd, FGR32Opnd>,
                  ABSS_FM<0xd, 16>, ISA_MIPS2_NOT_R5900;
  def CEIL_W_S  : MMRel, StdMMR6Rel,
                  ABSS_FT<"ceil.w.s", FGR32Opnd, FGR32Opnd>,
                  ABSS_FM<0xe, 16>, ISA_MIPS2_NOT_R5900;
  def FLOOR_W_S : MMRel, StdMMR6Rel,
                  ABSS_FT<"floor.w.s", FGR32Opnd, FGR32Opnd>,
                  ABSS_FM<0xf, 16>, ISA_MIPS2_NOT_R5900;

  defm TRUNC_W : ROUND_M<"trunc.w.d">, ABSS_FM<0xd, 17>, ISA_MIPS2;
  defm CEIL_W  : ROUND_M<"ceil.w.d">, ABSS_FM<0xe, 17>, ISA_MIPS2;
  defm FLOOR_W : ROUND_M<"floor.w.d">, ABSS_FM<0xf, 17>, ISA_MIPS2;

  let Uses = [FCR31] in {
    def CVT_W_S   : MMRel, ABSS_FT<"cvt.w.s", FGR32Opnd, FGR32Opnd>, // fp
                    ABSS_FM<0x24, 16>, ISA_MIPS1;
    defm CVT_W   : ROUND_M<"cvt.w.d">, ABSS_FM<0x24, 17>, ISA_MIPS1;
  }
}

def MipsRecip : SDNode<"MipsISD::RECIP", SDTFPUnaryOp>;
def MipsRsqrt : SDNode<"MipsISD::RSQRT", SDTFPUnaryOp>;

let AdditionalPredicates = [NotInMicroMips], mayRaiseFPException = 1, Uses = [FCR31] in {
  def RECIP_S : MMRel, ABSS_FT<"recip.s", FGR32Opnd, FGR32Opnd,
                               MipsRecip>,
                ABSS_FM<0b010101, 0x10>, INSN_MIPS4_32R2;
  def RECIP_D32 : MMRel, ABSS_FT<"recip.d", AFGR64Opnd, AFGR64Opnd>,
                  ABSS_FM<0b010101, 0x11>, INSN_MIPS4_32R2, FGR_32 {
    let BaseOpcode = "RECIP_D32";
  }
  let DecoderNamespace = "MipsFP64" in
    def RECIP_D64 : MMRel, ABSS_FT<"recip.d", FGR64Opnd, FGR64Opnd,
                                   MipsRecip>,
                    ABSS_FM<0b010101, 0x11>,
                    INSN_MIPS4_32R2, FGR_64;
  def RSQRT_S : MMRel, ABSS_FT<"rsqrt.s", FGR32Opnd, FGR32Opnd,
                               MipsRsqrt>,
                ABSS_FM<0b010110, 0x10>, INSN_MIPS4_32R2;
  def RSQRT_D32 : MMRel, ABSS_FT<"rsqrt.d", AFGR64Opnd, AFGR64Opnd>,
                  ABSS_FM<0b010110, 0x11>, INSN_MIPS4_32R2, FGR_32 {
    let BaseOpcode = "RSQRT_D32";
  }
  let DecoderNamespace = "MipsFP64" in
    def RSQRT_D64 : MMRel, ABSS_FT<"rsqrt.d", FGR64Opnd, FGR64Opnd,
                                   MipsRsqrt>,
                    ABSS_FM<0b010110, 0x11>,
                    INSN_MIPS4_32R2, FGR_64;
}

let DecoderNamespace = "MipsFP64", mayRaiseFPException = 1 in {
  let AdditionalPredicates = [NotInMicroMips] in {
  def ROUND_L_S : ABSS_FT<"round.l.s", FGR64Opnd, FGR32Opnd>,
                  ABSS_FM<0x8, 16>, INSN_MIPS3_32R2, FGR_64;
  def ROUND_L_D64 : ABSS_FT<"round.l.d", FGR64Opnd, FGR64Opnd>,
                    ABSS_FM<0x8, 17>, INSN_MIPS3_32R2, FGR_64;
  def TRUNC_L_S : ABSS_FT<"trunc.l.s", FGR64Opnd, FGR32Opnd>,
                  ABSS_FM<0x9, 16>, INSN_MIPS3_32R2, FGR_64;
  def TRUNC_L_D64 : ABSS_FT<"trunc.l.d", FGR64Opnd, FGR64Opnd>,
                    ABSS_FM<0x9, 17>, INSN_MIPS3_32R2, FGR_64;
  def CEIL_L_S  : ABSS_FT<"ceil.l.s", FGR64Opnd, FGR32Opnd>,
                  ABSS_FM<0xa, 16>, INSN_MIPS3_32R2, FGR_64;
  def CEIL_L_D64 : ABSS_FT<"ceil.l.d", FGR64Opnd, FGR64Opnd>,
                   ABSS_FM<0xa, 17>, INSN_MIPS3_32R2, FGR_64;
  def FLOOR_L_S : ABSS_FT<"floor.l.s", FGR64Opnd, FGR32Opnd>,
                  ABSS_FM<0xb, 16>, INSN_MIPS3_32R2, FGR_64;
  def FLOOR_L_D64 : ABSS_FT<"floor.l.d", FGR64Opnd, FGR64Opnd>,
                    ABSS_FM<0xb, 17>, INSN_MIPS3_32R2, FGR_64;
  }
}

let AdditionalPredicates = [NotInMicroMips], mayRaiseFPException = 1, Uses = [FCR31] in{
  def CVT_S_W : MMRel, ABSS_FT<"cvt.s.w", FGR32Opnd, FGR32Opnd>,
                ABSS_FM<0x20, 20>, ISA_MIPS1;
  def CVT_L_S : MMRel, ABSS_FT<"cvt.l.s", FGR64Opnd, FGR32Opnd>,
                ABSS_FM<0x25, 16>, INSN_MIPS3_32R2;
  def CVT_L_D64: MMRel, ABSS_FT<"cvt.l.d", FGR64Opnd, FGR64Opnd>,
                 ABSS_FM<0x25, 17>, INSN_MIPS3_32R2;
}

let AdditionalPredicates = [NotInMicroMips], mayRaiseFPException = 1, Uses = [FCR31] in {
  def CVT_S_D32 : MMRel, ABSS_FT<"cvt.s.d", FGR32Opnd, AFGR64Opnd>,
                  ABSS_FM<0x20, 17>, ISA_MIPS1, FGR_32;
  def CVT_D32_S : MMRel, ABSS_FT<"cvt.d.s", AFGR64Opnd, FGR32Opnd>,
                  ABSS_FM<0x21, 16>, ISA_MIPS1, FGR_32;
  def CVT_D32_W : MMRel, ABSS_FT<"cvt.d.w", AFGR64Opnd, FGR32Opnd>,
                  ABSS_FM<0x21, 20>, ISA_MIPS1, FGR_32;
}

let DecoderNamespace = "MipsFP64", AdditionalPredicates = [NotInMicroMips] in {
  let mayRaiseFPException = 1, Uses = [FCR31] in {
    def FADD_PS64   : ADDS_FT<"add.ps", FGR64Opnd, 0>,
                      ADDS_FM<0x0, 22>,
                      ISA_MIPS32R2_NOT_32R6_64R6, FGR_64;
    def FMUL_PS64   : ADDS_FT<"mul.ps", FGR64Opnd, 0>,
                      ADDS_FM<0x2, 22>,
                      ISA_MIPS32R2_NOT_32R6_64R6, FGR_64;
    def FSUB_PS64   : ADDS_FT<"sub.ps", FGR64Opnd, 0>,
                      ADDS_FM<0x1, 22>,
                      ISA_MIPS32R2_NOT_32R6_64R6, FGR_64;
    def CVT_PS_S64  : CVT_PS_S_FT<"cvt.ps.s", FGR64Opnd, FGR32Opnd, 0>,
                      ADDS_FM<0x26, 16>,
                      ISA_MIPS32R2_NOT_32R6_64R6, FGR_64;
  }

  def PLL_PS64    : ADDS_FT<"pll.ps", FGR64Opnd, 0>,
                    ADDS_FM<0x2C, 22>,
                    ISA_MIPS32R2_NOT_32R6_64R6, FGR_64;
  def PLU_PS64    : ADDS_FT<"plu.ps", FGR64Opnd, 0>,
                    ADDS_FM<0x2D, 22>,
                    ISA_MIPS32R2_NOT_32R6_64R6, FGR_64;
  def PUL_PS64    : ADDS_FT<"pul.ps", FGR64Opnd, 0>,
                    ADDS_FM<0x2E, 22>,
                    ISA_MIPS32R2_NOT_32R6_64R6, FGR_64;
  def PUU_PS64    : ADDS_FT<"puu.ps", FGR64Opnd, 0>,
                    ADDS_FM<0x2F, 22>,
                    ISA_MIPS32R2_NOT_32R6_64R6, FGR_64;
  def CVT_S_PU64  : ABSS_FT<"cvt.s.pu", FGR32Opnd, FGR64Opnd>,
                    ABSS_FM<0x20, 22>,
                    ISA_MIPS32R2_NOT_32R6_64R6, FGR_64;
  def CVT_S_PL64  : ABSS_FT<"cvt.s.pl", FGR32Opnd, FGR64Opnd>,
                    ABSS_FM<0x28, 22>,
                    ISA_MIPS32R2_NOT_32R6_64R6, FGR_64;
}

let DecoderNamespace = "MipsFP64", mayRaiseFPException = 1, Uses = [FCR31] in {
  let AdditionalPredicates = [HasMips3D] in {
    def ADDR_PS64   : ADDS_FT<"addr.ps", FGR64Opnd, 0>,
                      ADDS_FM<0x18, 22>, ISA_MIPS32R2_NOT_32R6_64R6, FGR_64;
    def MULR_PS64   : ADDS_FT<"mulr.ps", FGR64Opnd, 0>,
                      ADDS_FM<0x1a, 22>, ISA_MIPS32R2_NOT_32R6_64R6, FGR_64;
    def CVT_PS_PW64 : ABSS_FT<"cvt.ps.pw", FGR64Opnd, FGR64Opnd>,
                      ABSS_FM<0x26, 20>,
                      ISA_MIPS32R2_NOT_32R6_64R6, FGR_64;
    def CVT_PW_PS64 : ABSS_FT<"cvt.pw.ps", FGR64Opnd, FGR64Opnd>,
                      ABSS_FM<0x24, 22>,
                      ISA_MIPS32R2_NOT_32R6_64R6, FGR_64;
  }
}

let DecoderNamespace = "MipsFP64", mayRaiseFPException = 1, Uses = [FCR31] in {
  let AdditionalPredicates = [NotInMicroMips] in {
    def CVT_S_L   : ABSS_FT<"cvt.s.l", FGR32Opnd, FGR64Opnd>,
                    ABSS_FM<0x20, 21>, INSN_MIPS3_32R2, FGR_64;
    def CVT_S_D64 : ABSS_FT<"cvt.s.d", FGR32Opnd, FGR64Opnd>,
                    ABSS_FM<0x20, 17>, ISA_MIPS1, FGR_64;
    def CVT_D64_W : ABSS_FT<"cvt.d.w", FGR64Opnd, FGR32Opnd>,
                    ABSS_FM<0x21, 20>, ISA_MIPS1, FGR_64;
    def CVT_D64_S : ABSS_FT<"cvt.d.s", FGR64Opnd, FGR32Opnd>,
                    ABSS_FM<0x21, 16>, ISA_MIPS1, FGR_64;
    def CVT_D64_L : ABSS_FT<"cvt.d.l", FGR64Opnd, FGR64Opnd>,
                    ABSS_FM<0x21, 21>, INSN_MIPS3_32R2, FGR_64;
  }
}

// These expand to an MTC1 or DMTC1 and a CVT, which uses the rounding mode
// and may raise an exception.
let isPseudo = 1, isCodeGenOnly = 1, mayRaiseFPException = 1,
    Uses = [FCR31] in {
  def PseudoCVT_S_W : ABSS_FT<"", FGR32Opnd, GPR32Opnd>;
  let Predicates = [IsNotSingleFloat] in {
    def PseudoCVT_D32_W : ABSS_FT<"", AFGR64Opnd, GPR32Opnd>;
    def PseudoCVT_S_L : ABSS_FT<"", FGR64Opnd, GPR64Opnd>;
    def PseudoCVT_D64_W : ABSS_FT<"", FGR64Opnd, GPR32Opnd>;
    def PseudoCVT_D64_L : ABSS_FT<"", FGR64Opnd, GPR64Opnd>;
  }
}

let AdditionalPredicates = [NotInMicroMips] in {
  def FABS_S : MMRel, ABSS_FT<"abs.s", FGR32Opnd, FGR32Opnd, fabs>,
               ABSS_FM<0x5, 16>, ISA_MIPS1;
  defm FABS : ABSS_M<"abs.d", fabs>, ABSS_FM<0x5, 17>, ISA_MIPS1;
}
let Predicates = FABS_S.Predicates in
def : Pat<(ABSS_FT_PatFrag<fabs> FGR32Opnd:$fs), (FABS_S FGR32Opnd:$fs)>;
let Predicates = FABS_D32.Predicates in
def : Pat<(ABSS_FT_PatFrag<fabs> AFGR64Opnd:$fs), (FABS_D32 AFGR64Opnd:$fs)>;
let Predicates = FABS_D64.Predicates in
def : Pat<(ABSS_FT_PatFrag<fabs> FGR64Opnd:$fs), (FABS_D64 FGR64Opnd:$fs)>;

def FNEG_S : MMRel, ABSS_FT<"neg.s", FGR32Opnd, FGR32Opnd, fneg>,
             ABSS_FM<0x7, 16>, ISA_MIPS1;
let AdditionalPredicates = [NotInMicroMips] in {
  defm FNEG : ABSS_M<"neg.d", fneg>, ABSS_FM<0x7, 17>, ISA_MIPS1;
}

let AdditionalPredicates = [NotInMicroMips], mayRaiseFPException = 1, Uses = [FCR31] in {
  def FSQRT_S : MMRel, StdMMR6Rel, ABSS_FT<"sqrt.s", FGR32Opnd, FGR32Opnd,
                any_fsqrt>, ABSS_FM<0x4, 16>, ISA_MIPS2_NOT_R5900;
  defm FSQRT : ABSS_M<"sqrt.d", any_fsqrt>, ABSS_FM<0x4, 17>, ISA_MIPS2;

  // The R5900 sqrt.s reads its operand from the ft field.
  let DecoderNamespace = "R5900" in
  def FSQRT_S_R5900 : ABSS_FT<"sqrt.s", FGR32Opnd, FGR32Opnd, any_fsqrt>,
                      SQRT_S_R5900_FM, ISA_R5900;
}

// The odd-numbered registers are only referenced when doing loads,
// stores, and moves between floating-point and integer registers.
// When defining instructions, we reference all 32-bit registers,
// regardless of register aliasing.

/// Move Control Registers From/To CPU Registers
let AdditionalPredicates = [NotInMicroMips] in {
  def CFC1 : MMRel, MFC1_FT<"cfc1", GPR32Opnd, CCROpnd>, MFC1_FM<2>,
             ISA_MIPS1;
  // The FP condition codes are bits of the FCSR ($31), $fcc0 bit 23 and
  // $fcc1-$fcc7 bits 25-31, and on MIPS32 and MIPS64, also of the FCCR ($25).
  let Defs = [FCC0, FCC1, FCC2, FCC3, FCC4, FCC5, FCC6, FCC7] in
  def CTC1 : MMRel, MTC1_FT<"ctc1", CCROpnd, GPR32Opnd>, MFC1_FM<6>,
             ISA_MIPS1;

  def MFC1 : MMRel, StdMMR6Rel, MFC1_FT<"mfc1", GPR32Opnd, FGR32Opnd,
                                        bitconvert>, MFC1_FM<0>, ISA_MIPS1;
  def MFC1_D64 : MFC1_FT<"mfc1", GPR32Opnd, FGR64Opnd>, MFC1_FM<0>,
                 ISA_MIPS1, FGR_64 {
    let DecoderNamespace = "MipsFP64";
  }
  def MTC1 : MMRel, StdMMR6Rel, MTC1_FT<"mtc1", FGR32Opnd, GPR32Opnd,
                                        bitconvert>, MFC1_FM<4>, ISA_MIPS1;
  def MTC1_D64 : MTC1_FT<"mtc1", FGR64Opnd, GPR32Opnd>, MFC1_FM<4>,
                 ISA_MIPS1, FGR_64 {
    let DecoderNamespace = "MipsFP64";
  }

  def MFHC1_D32 : MMRel, MFC1_FT<"mfhc1", GPR32Opnd, AFGR64Opnd>,
                  MFC1_FM<3>, ISA_MIPS32R2, FGR_32;
  def MFHC1_D64 : MFC1_FT<"mfhc1", GPR32Opnd, FGR64Opnd>,
                  MFC1_FM<3>, ISA_MIPS32R2, FGR_64 {
    let DecoderNamespace = "MipsFP64";
  }

  def MTHC1_D32 : MMRel, StdMMR6Rel,
                  MTC1_64_FT<"mthc1", AFGR64Opnd, GPR32Opnd>,
                  MFC1_FM<7>, ISA_MIPS32R2, FGR_32;
  def MTHC1_D64 : MTC1_64_FT<"mthc1", FGR64Opnd, GPR32Opnd>,
                  MFC1_FM<7>, ISA_MIPS32R2, FGR_64 {
    let DecoderNamespace = "MipsFP64";
  }

  let AdditionalPredicates = [IsNotSingleFloat] in {
    def DMTC1 : MTC1_FT<"dmtc1", FGR64Opnd, GPR64Opnd, bitconvert>,
                MFC1_FM<5>,
                ISA_MIPS3;
    def DMFC1 : MFC1_FT<"dmfc1", GPR64Opnd, FGR64Opnd, bitconvert>,
                MFC1_FM<1>,
                ISA_MIPS3;
  }
  let isMoveReg = 1 in {
    def FMOV_S   : MMRel, ABSS_FT<"mov.s", FGR32Opnd, FGR32Opnd>,
                   ABSS_FM<0x6, 16>, ISA_MIPS1;
    defm FMOV : ABSS_M<"mov.d">, ABSS_FM<0x6, 17>, ISA_MIPS1;
  } // isMoveReg
}

/// Floating Point Memory Instructions
let AdditionalPredicates = [NotInMicroMips] in {
  def LWC1 : MMRel, LW_FT<"lwc1", FGR32Opnd, mem_simm16, load>,
             LW_FM<0x31>, ISA_MIPS1;
  def SWC1 : MMRel, SW_FT<"swc1", FGR32Opnd, mem_simm16, store>,
             LW_FM<0x39>, ISA_MIPS1;
}

let DecoderNamespace = "MipsFP64", AdditionalPredicates = [NotInMicroMips] in {
  def LDC164 : StdMMR6Rel, LW_FT<"ldc1", FGR64Opnd, mem_simm16, load>,
               LW_FM<0x35>, ISA_MIPS2, FGR_64 {
    let BaseOpcode = "LDC164";
  }
  def SDC164 : StdMMR6Rel, SW_FT<"sdc1", FGR64Opnd, mem_simm16, store>,
               LW_FM<0x3d>, ISA_MIPS2, FGR_64;
}

let AdditionalPredicates = [NotInMicroMips] in {
  def LDC1 : MMRel, StdMMR6Rel, LW_FT<"ldc1", AFGR64MemOpnd, mem_simm16,
                                      load>, LW_FM<0x35>, ISA_MIPS2, FGR_32 {
    let BaseOpcode = "LDC132";
  }
  def SDC1 : MMRel, SW_FT<"sdc1", AFGR64MemOpnd, mem_simm16, store>,
             LW_FM<0x3d>, ISA_MIPS2, FGR_32 {
    let BaseOpcode = "SDC132";
  }
}

// Indexed loads and stores.
// Base register + offset register addressing mode (indicated by "x" in the
// instruction mnemonic).
def LWXC1 : MMRel, LWXC1_FT<"lwxc1", FGR32Opnd, load>, LWXC1_FM<0>,
            INSN_MIPS4_32R2_NOT_32R6_64R6;
def SWXC1 : MMRel, SWXC1_FT<"swxc1", FGR32Opnd, store>, SWXC1_FM<8>,
            INSN_MIPS4_32R2_NOT_32R6_64R6;

let AdditionalPredicates = [NotInMicroMips] in {
  def LDXC1 : LWXC1_FT<"ldxc1", AFGR64Opnd, load>, LWXC1_FM<1>,
              INSN_MIPS4_32R2_NOT_32R6_64R6, FGR_32;
  def SDXC1 : SWXC1_FT<"sdxc1", AFGR64Opnd, store>, SWXC1_FM<9>,
              INSN_MIPS4_32R2_NOT_32R6_64R6, FGR_32;
}

let DecoderNamespace="MipsFP64" in {
  def LDXC164 : LWXC1_FT<"ldxc1", FGR64Opnd, load>, LWXC1_FM<1>,
                INSN_MIPS4_32R2_NOT_32R6_64R6, FGR_64;
  def SDXC164 : SWXC1_FT<"sdxc1", FGR64Opnd, store>, SWXC1_FM<9>,
                INSN_MIPS4_32R2_NOT_32R6_64R6, FGR_64;
}

// Load/store doubleword indexed unaligned.
// FIXME: This instruction should not be defined for FGR_32.
let AdditionalPredicates = [NotInMicroMips] in {
  def LUXC1 : MMRel, LWXC1_FT<"luxc1", AFGR64Opnd>, LWXC1_FM<0x5>,
              INSN_MIPS5_32R2_NOT_32R6_64R6, FGR_32;
  def SUXC1 : MMRel, SWXC1_FT<"suxc1", AFGR64Opnd>, SWXC1_FM<0xd>,
              INSN_MIPS5_32R2_NOT_32R6_64R6, FGR_32;
}

let AdditionalPredicates = [NotInMicroMips],
    DecoderNamespace="MipsFP64" in {
  def LUXC164 : LWXC1_FT<"luxc1", FGR64Opnd>, LWXC1_FM<0x5>,
                INSN_MIPS5_32R2_NOT_32R6_64R6, FGR_64;
  def SUXC164 : SWXC1_FT<"suxc1", FGR64Opnd>, SWXC1_FM<0xd>,
                INSN_MIPS5_32R2_NOT_32R6_64R6, FGR_64;
}

/// Floating-point Arithmetic
let AdditionalPredicates = [NotInMicroMips], mayRaiseFPException = 1, Uses = [FCR31] in {
  def FADD_S : MMRel, ADDS_FT<"add.s", FGR32Opnd, 1, any_fadd>,
               ADDS_FM<0x00, 16>, ISA_MIPS1;
  defm FADD :  ADDS_M<"add.d", 1, any_fadd>, ADDS_FM<0x00, 17>,
               ISA_MIPS1;
  def FDIV_S : MMRel, ADDS_FT<"div.s", FGR32Opnd, 0, any_fdiv>,
               ADDS_FM<0x03, 16>, ISA_MIPS1;
  defm FDIV :  ADDS_M<"div.d", 0, any_fdiv>, ADDS_FM<0x03, 17>,
               ISA_MIPS1;
  def FMUL_S : MMRel, ADDS_FT<"mul.s", FGR32Opnd, 1, any_fmul>,
               ADDS_FM<0x02, 16>, ISA_MIPS1;
  defm FMUL :  ADDS_M<"mul.d", 1, any_fmul>, ADDS_FM<0x02, 17>,
               ISA_MIPS1;
  def FSUB_S : MMRel, ADDS_FT<"sub.s", FGR32Opnd, 0, any_fsub>,
               ADDS_FM<0x01, 16>, ISA_MIPS1;
  defm FSUB :  ADDS_M<"sub.d", 0, any_fsub>, ADDS_FM<0x01, 17>,
               ISA_MIPS1;
}

let AdditionalPredicates = [NotInMicroMips, HasMadd4], mayRaiseFPException = 1, Uses = [FCR31] in {
  def MADD_S : MMRel, MADDS_FT<"madd.s", FGR32Opnd, any_fadd>,
               MADDS_FM<4, 0>, INSN_MIPS4_32R2_NOT_32R6_64R6;
  def MSUB_S : MMRel, MADDS_FT<"msub.s", FGR32Opnd, any_fsub>,
               MADDS_FM<5, 0>, INSN_MIPS4_32R2_NOT_32R6_64R6;

  def MADD_D32 : MMRel, MADDS_FT<"madd.d", AFGR64Opnd, any_fadd>,
                 MADDS_FM<4, 1>, INSN_MIPS4_32R2_NOT_32R6_64R6, FGR_32;
  def MSUB_D32 : MMRel, MADDS_FT<"msub.d", AFGR64Opnd, any_fsub>,
                 MADDS_FM<5, 1>, INSN_MIPS4_32R2_NOT_32R6_64R6, FGR_32;

  let DecoderNamespace = "MipsFP64" in {
    def MADD_D64 : MADDS_FT<"madd.d", FGR64Opnd, any_fadd>,
                   MADDS_FM<4, 1>, INSN_MIPS4_32R2_NOT_32R6_64R6, FGR_64;
    def MSUB_D64 : MADDS_FT<"msub.d", FGR64Opnd, any_fsub>,
                   MADDS_FM<5, 1>, INSN_MIPS4_32R2_NOT_32R6_64R6, FGR_64;
  }
}

let AdditionalPredicates = [HasMadd4, NotInMicroMips], mayRaiseFPException = 1, Uses = [FCR31] in {
  def NMADD_S : MMRel, NMADDS_FT<"nmadd.s", FGR32Opnd>,
                MADDS_FM<6, 0>, INSN_MIPS4_32R2_NOT_32R6_64R6;
  def NMSUB_S : MMRel, NMADDS_FT<"nmsub.s", FGR32Opnd>,
                MADDS_FM<7, 0>, INSN_MIPS4_32R2_NOT_32R6_64R6;

  def NMADD_D32 : MMRel, NMADDS_FT<"nmadd.d", AFGR64Opnd>,
                  MADDS_FM<6, 1>, INSN_MIPS4_32R2_NOT_32R6_64R6, FGR_32;
  def NMSUB_D32 : MMRel, NMADDS_FT<"nmsub.d", AFGR64Opnd>,
                  MADDS_FM<7, 1>, INSN_MIPS4_32R2_NOT_32R6_64R6, FGR_32;

  let DecoderNamespace = "MipsFP64" in {
    def NMADD_D64 : NMADDS_FT<"nmadd.d", FGR64Opnd>,
                    MADDS_FM<6, 1>, INSN_MIPS4_32R2_NOT_32R6_64R6, FGR_64;
    def NMSUB_D64 : NMADDS_FT<"nmsub.d", FGR64Opnd>,
                    MADDS_FM<7, 1>, INSN_MIPS4_32R2_NOT_32R6_64R6, FGR_64;
  }
}
let Predicates = NMADD_S.Predicates in
def : Pat<(NMADDS_FT_PatFrag<any_fadd> FGR32Opnd:$fr, FGR32Opnd:$fs, FGR32Opnd:$ft),
          (NMADD_S FGR32Opnd:$fr, FGR32Opnd:$fs, FGR32Opnd:$ft)>;
let Predicates = NMSUB_S.Predicates in
def : Pat<(NMADDS_FT_PatFrag<any_fsub> FGR32Opnd:$fr, FGR32Opnd:$fs, FGR32Opnd:$ft),
          (NMSUB_S FGR32Opnd:$fr, FGR32Opnd:$fs, FGR32Opnd:$ft)>;
let Predicates = NMADD_D32.Predicates in
def : Pat<(NMADDS_FT_PatFrag<any_fadd> AFGR64Opnd:$fr, AFGR64Opnd:$fs, AFGR64Opnd:$ft),
          (NMADD_D32 AFGR64Opnd:$fr, AFGR64Opnd:$fs, AFGR64Opnd:$ft)>;
let Predicates = NMSUB_D32.Predicates in
def : Pat<(NMADDS_FT_PatFrag<any_fsub> AFGR64Opnd:$fr, AFGR64Opnd:$fs, AFGR64Opnd:$ft),
          (NMSUB_D32 AFGR64Opnd:$fr, AFGR64Opnd:$fs, AFGR64Opnd:$ft)>;
let Predicates = NMADD_D64.Predicates in
def : Pat<(NMADDS_FT_PatFrag<any_fadd> FGR64Opnd:$fr, FGR64Opnd:$fs, FGR64Opnd:$ft),
          (NMADD_D64 FGR64Opnd:$fr, FGR64Opnd:$fs, FGR64Opnd:$ft)>;
let Predicates = NMSUB_D64.Predicates in
def : Pat<(NMADDS_FT_PatFrag<any_fsub> FGR64Opnd:$fr, FGR64Opnd:$fs, FGR64Opnd:$ft),
          (NMSUB_D64 FGR64Opnd:$fr, FGR64Opnd:$fs, FGR64Opnd:$ft)>;
//===----------------------------------------------------------------------===//
// Floating Point Branch Codes
//===----------------------------------------------------------------------===//
// Mips branch codes. These correspond to condcode in MipsInstrInfo.h.
// They must be kept in synch.
def MIPS_BRANCH_F  : PatLeaf<(i32 0)>;
def MIPS_BRANCH_T  : PatLeaf<(i32 1)>;

let AdditionalPredicates = [NotInMicroMips] in {
  def BC1F : MMRel, BC1F_FT<"bc1f", brtarget, MIPS_BRANCH_F>,
             BC1F_FM<0, 0>, ISA_MIPS1_NOT_32R6_64R6;
  def BC1FL : MMRel, BC1XL_FT<"bc1fl", brtarget>,
              BC1F_FM<1, 0>, ISA_MIPS2_NOT_32R6_64R6;
  def BC1T : MMRel, BC1F_FT<"bc1t", brtarget, MIPS_BRANCH_T>,
             BC1F_FM<0, 1>, ISA_MIPS1_NOT_32R6_64R6;
  def BC1TL : MMRel, BC1XL_FT<"bc1tl", brtarget>,
              BC1F_FM<1, 1>, ISA_MIPS2_NOT_32R6_64R6;

/// Floating Point Compare
  def FCMP_S32 : MMRel, CEQS_FT<"s", FGR32, MipsAnyFPCmp>, CEQS_FM<16>,
                 ISA_MIPS1_NOT_32R6_64R6 {

  // FIXME: This is a required to work around the fact that these instructions
  //        only use $fcc0. Ideally, MipsFPCmp nodes could be removed and the
  //        fcc register set is used directly.
  bits<3> fcc = 0;
  }
  def FCMP_D32 : MMRel, CEQS_FT<"d", AFGR64, MipsAnyFPCmp>, CEQS_FM<17>,
                 ISA_MIPS1_NOT_32R6_64R6, FGR_32 {
  // FIXME: This is a required to work around the fact that these instructions
  //        only use $fcc0. Ideally, MipsFPCmp nodes could be removed and the
  //        fcc register set is used directly.
  bits<3> fcc = 0;
  }
}
let DecoderNamespace = "MipsFP64" in
def FCMP_D64 : CEQS_FT<"d", FGR64, MipsAnyFPCmp>, CEQS_FM<17>,
               ISA_MIPS1_NOT_32R6_64R6, FGR_64 {
  // FIXME: This is a required to work around the fact that thiese instructions
  //        only use $fcc0. Ideally, MipsFPCmp nodes could be removed and the
  //        fcc register set is used directly.
  bits<3> fcc = 0;
}

//===----------------------------------------------------------------------===//
// Floating Point Pseudo-Instructions
//===----------------------------------------------------------------------===//

// This pseudo instr gets expanded into 2 mtc1 instrs after register
// allocation.
class BuildPairF64Base<RegisterOperand RO> :
  PseudoSE<(outs RO:$dst), (ins GPR32Opnd:$lo, GPR32Opnd:$hi),
           [(set RO:$dst, (MipsBuildPairF64 GPR32Opnd:$lo, GPR32Opnd:$hi))]>;

def BuildPairF64 : BuildPairF64Base<AFGR64Opnd>, FGR_32, HARDFLOAT;
def BuildPairF64_64 : BuildPairF64Base<FGR64Opnd>, FGR_64, HARDFLOAT;

// Load and store an AFGR64 register as two words with lwc1 and swc1, given
// the address of the word at the lower address and of the word at the higher
// address. They are expanded after register allocation, so that no FGR32
// register holds half of the f64 on its own.
let mayLoad = 1, hasSideEffects = 0 in
def LOAD_AFGR64 : PseudoSE<(outs AFGR64Opnd:$fd),
                           (ins MemBase:$base0, mem_simm16:$offset0,
                                MemBase:$base1, mem_simm16:$offset1), []>,
                  HARDFLOAT;
let mayStore = 1, hasSideEffects = 0 in
def STORE_AFGR64 : PseudoSE<(outs),
                            (ins AFGR64Opnd:$fd, MemBase:$base0,
                                 mem_simm16:$offset0, MemBase:$base1,
                                 mem_simm16:$offset1), []>,
                   HARDFLOAT;

// This pseudo instr gets expanded into 2 mfc1 instrs after register
// allocation.
// if n is 0, lower part of src is extracted.
// if n is 1, higher part of src is extracted.
// This node has associated scheduling information as the pre RA scheduler
// asserts otherwise.
class ExtractElementF64Base<RegisterOperand RO> :
  PseudoSE<(outs GPR32Opnd:$dst), (ins RO:$src, i32imm:$n),
           [(set GPR32Opnd:$dst, (MipsExtractElementF64 RO:$src, imm:$n))]>;

def ExtractElementF64 : ExtractElementF64Base<AFGR64Opnd>, FGR_32, HARDFLOAT;
def ExtractElementF64_64 : ExtractElementF64Base<FGR64Opnd>, FGR_64, HARDFLOAT;

def PseudoTRUNC_W_S : MipsAsmPseudoInst<(outs FGR32Opnd:$fd),
                                        (ins FGR32Opnd:$fs, GPR32Opnd:$rs),
                                        "trunc.w.s\t$fd, $fs, $rs">;

def PseudoTRUNC_W_D32 : MipsAsmPseudoInst<(outs FGR32Opnd:$fd),
                                          (ins AFGR64Opnd:$fs, GPR32Opnd:$rs),
                                          "trunc.w.d\t$fd, $fs, $rs">,
                        FGR_32, HARDFLOAT;

def PseudoTRUNC_W_D : MipsAsmPseudoInst<(outs FGR32Opnd:$fd),
                                        (ins FGR64Opnd:$fs, GPR32Opnd:$rs),
                                        "trunc.w.d\t$fd, $fs, $rs">,
                      FGR_64, HARDFLOAT;

def LoadImmSingleGPR : MipsAsmPseudoInst<(outs GPR32Opnd:$rd),
                                         (ins imm64:$fpimm),
                                         "li.s\t$rd, $fpimm">;

def LoadImmSingleFGR : MipsAsmPseudoInst<(outs StrictlyFGR32Opnd:$rd),
                                         (ins imm64:$fpimm),
                                         "li.s\t$rd, $fpimm">,
                       HARDFLOAT;

def LoadImmDoubleGPR : MipsAsmPseudoInst<(outs GPR32Opnd:$rd),
                                         (ins imm64:$fpimm),
                                         "li.d\t$rd, $fpimm">;

def LoadImmDoubleFGR_32 : MipsAsmPseudoInst<(outs StrictlyAFGR64Opnd:$rd),
                                            (ins imm64:$fpimm),
                                            "li.d\t$rd, $fpimm">,
                          FGR_32, HARDFLOAT;

def LoadImmDoubleFGR : MipsAsmPseudoInst<(outs StrictlyFGR64Opnd:$rd),
                                         (ins imm64:$fpimm),
                                         "li.d\t$rd, $fpimm">,
                       FGR_64, HARDFLOAT;

// MIPS I has no trunc.w.fmt. These pseudos are expanded by a custom inserter
// into cvt.w.fmt with the rounding mode set to round toward zero.
let usesCustomInserter = 1, hasNoSchedulingInfo = 1 in {
  def PseudoTRUNC_W_S_M1 : PseudoSE<(outs FGR32Opnd:$fd),
                                    (ins FGR32Opnd:$fs), []>, HARDFLOAT;
  def PseudoTRUNC_W_D32_M1 : PseudoSE<(outs FGR32Opnd:$fd),
                                      (ins AFGR64Opnd:$fs), []>, FGR_32,
                             HARDFLOAT;
}

def SDC1_M1 : MipsAsmPseudoInst<(outs AFGR64Opnd:$fd),
                                (ins MemBase:$base, mem_simm16:$offset),
                                "s.d\t$fd, ${offset}(${base})">,
              FGR_32, ISA_MIPS1, HARDFLOAT;

def LDC1_M1 : MipsAsmPseudoInst<(outs AFGR64Opnd:$fd),
                                (ins MemBase:$base, mem_simm16:$offset),
                                "l.d\t$fd, ${offset}(${base})">,
              FGR_32, ISA_MIPS1, HARDFLOAT;

//===----------------------------------------------------------------------===//
// InstAliases.
//===----------------------------------------------------------------------===//
def : MipsInstAlias
        <"s.s $fd, ${offset}(${base})",
         (SWC1 FGR32Opnd:$fd, MemBase:$base, mem_simm16:$offset), 0>,
      ISA_MIPS1, HARDFLOAT;
def : MipsInstAlias
        <"s.d $fd, ${offset}(${base})",
         (SDC1 AFGR64Opnd:$fd, MemBase:$base, mem_simm16:$offset), 0>,
      FGR_32, ISA_MIPS2, HARDFLOAT;
def : MipsInstAlias
        <"s.d $fd, ${offset}(${base})",
         (SDC164 FGR64Opnd:$fd, MemBase:$base, mem_simm16:$offset), 0>,
      FGR_64, ISA_MIPS2, HARDFLOAT;
def : MipsInstAlias
        <"s.d $fd, ${offset}(${base})",
         (SDC1_M1 AFGR64Opnd:$fd, MemBase:$base, mem_simm16:$offset), 0>,
      FGR_32, ISA_MIPS1, HARDFLOAT;

def : MipsInstAlias
        <"l.s $fd, ${offset}(${base})",
         (LWC1 FGR32Opnd:$fd, MemBase:$base, mem_simm16:$offset), 0>,
      ISA_MIPS1, HARDFLOAT;
def : MipsInstAlias
        <"l.d $fd, ${offset}(${base})",
         (LDC1 AFGR64Opnd:$fd, MemBase:$base, mem_simm16:$offset), 0>,
      FGR_32, ISA_MIPS2, HARDFLOAT;
def : MipsInstAlias
        <"l.d $fd, ${offset}(${base})",
         (LDC164 FGR64Opnd:$fd, MemBase:$base, mem_simm16:$offset), 0>,
      FGR_64, ISA_MIPS2, HARDFLOAT;
def : MipsInstAlias
        <"l.d $fd, ${offset}(${base})",
         (LDC1_M1 AFGR64Opnd:$fd, MemBase:$base, mem_simm16:$offset), 0>,
      FGR_32, ISA_MIPS1, HARDFLOAT;

multiclass C_COND_ALIASES<string TypeStr, RegisterOperand RC> {
  def : MipsInstAlias<!strconcat("c.f.", TypeStr, " $fs, $ft"),
                      (!cast<Instruction>("C_F_"#NAME) FCC0,
                                                       RC:$fs, RC:$ft), 1>;
  def : MipsInstAlias<!strconcat("c.eq.", TypeStr, " $fs, $ft"),
                      (!cast<Instruction>("C_EQ_"#NAME) FCC0,
                                                        RC:$fs, RC:$ft), 1>;
  def : MipsInstAlias<!strconcat("c.olt.", TypeStr, " $fs, $ft"),
                      (!cast<Instruction>("C_OLT_"#NAME) FCC0,
                                                         RC:$fs, RC:$ft), 1>;
  def : MipsInstAlias<!strconcat("c.ole.", TypeStr, " $fs, $ft"),
                      (!cast<Instruction>("C_OLE_"#NAME) FCC0,
                                                         RC:$fs, RC:$ft), 1>;
}

multiclass C_COND_NOTR5900_ALIASES<string TypeStr, RegisterOperand RC> {
  def : MipsInstAlias<!strconcat("c.un.", TypeStr, " $fs, $ft"),
                      (!cast<Instruction>("C_UN_"#NAME) FCC0,
                                                        RC:$fs, RC:$ft), 1>;
  def : MipsInstAlias<!strconcat("c.ueq.", TypeStr, " $fs, $ft"),
                      (!cast<Instruction>("C_UEQ_"#NAME) FCC0,
                                                         RC:$fs, RC:$ft), 1>;
  def : MipsInstAlias<!strconcat("c.ult.", TypeStr, " $fs, $ft"),
                      (!cast<Instruction>("C_ULT_"#NAME) FCC0,
                                                         RC:$fs, RC:$ft), 1>;
  def : MipsInstAlias<!strconcat("c.ule.", TypeStr, " $fs, $ft"),
                      (!cast<Instruction>("C_ULE_"#NAME) FCC0,
                                                         RC:$fs, RC:$ft), 1>;
  def : MipsInstAlias<!strconcat("c.sf.", TypeStr, " $fs, $ft"),
                      (!cast<Instruction>("C_SF_"#NAME) FCC0,
                                                        RC:$fs, RC:$ft), 1>;
  def : MipsInstAlias<!strconcat("c.ngle.", TypeStr, " $fs, $ft"),
                      (!cast<Instruction>("C_NGLE_"#NAME) FCC0,
                                                          RC:$fs, RC:$ft), 1>;
  def : MipsInstAlias<!strconcat("c.seq.", TypeStr, " $fs, $ft"),
                      (!cast<Instruction>("C_SEQ_"#NAME) FCC0,
                                                         RC:$fs, RC:$ft), 1>;
  def : MipsInstAlias<!strconcat("c.ngl.", TypeStr, " $fs, $ft"),
                      (!cast<Instruction>("C_NGL_"#NAME) FCC0,
                                                         RC:$fs, RC:$ft), 1>;
  def : MipsInstAlias<!strconcat("c.lt.", TypeStr, " $fs, $ft"),
                      (!cast<Instruction>("C_LT_"#NAME) FCC0,
                                                        RC:$fs, RC:$ft), 1>;
  def : MipsInstAlias<!strconcat("c.nge.", TypeStr, " $fs, $ft"),
                      (!cast<Instruction>("C_NGE_"#NAME) FCC0,
                                                         RC:$fs, RC:$ft), 1>;
  def : MipsInstAlias<!strconcat("c.le.", TypeStr, " $fs, $ft"),
                      (!cast<Instruction>("C_LE_"#NAME) FCC0,
                                                        RC:$fs, RC:$ft), 1>;
  def : MipsInstAlias<!strconcat("c.ngt.", TypeStr, " $fs, $ft"),
                      (!cast<Instruction>("C_NGT_"#NAME) FCC0,
                                                         RC:$fs, RC:$ft), 1>;
}

multiclass BC1_ALIASES<Instruction BCTrue, string BCTrueString,
                       Instruction BCFalse, string BCFalseString> {
  def : MipsInstAlias<!strconcat(BCTrueString, " $offset"),
                                (BCTrue FCC0, brtarget:$offset), 1>;

  def : MipsInstAlias<!strconcat(BCFalseString, " $offset"),
                                (BCFalse FCC0, brtarget:$offset), 1>;
}

let AdditionalPredicates = [NotInMicroMips] in {
  defm S   : C_COND_ALIASES<"s", FGR32Opnd>, HARDFLOAT,
             ISA_MIPS1_NOT_32R6_64R6;
  defm S   : C_COND_NOTR5900_ALIASES<"s", FGR32Opnd>, HARDFLOAT,
             ISA_MIPS1_NOT_32R6_64R6_R5900;
  defm D32 : C_COND_ALIASES<"d", AFGR64Opnd>, HARDFLOAT,
             ISA_MIPS1_NOT_32R6_64R6, FGR_32;
  defm D32 : C_COND_NOTR5900_ALIASES<"d", AFGR64Opnd>, HARDFLOAT,
             ISA_MIPS1_NOT_32R6_64R6, FGR_32;
  defm D64 : C_COND_ALIASES<"d", FGR64Opnd>, HARDFLOAT,
             ISA_MIPS1_NOT_32R6_64R6, FGR_64;
  defm D64 : C_COND_NOTR5900_ALIASES<"d", FGR64Opnd>, HARDFLOAT,
             ISA_MIPS1_NOT_32R6_64R6, FGR_64;

  defm : BC1_ALIASES<BC1T, "bc1t", BC1F, "bc1f">, ISA_MIPS1_NOT_32R6_64R6,
         HARDFLOAT;
  defm : BC1_ALIASES<BC1TL, "bc1tl", BC1FL, "bc1fl">, ISA_MIPS2_NOT_32R6_64R6,
         HARDFLOAT;
}
//===----------------------------------------------------------------------===//
// Floating Point Patterns
//===----------------------------------------------------------------------===//
def : MipsPat<(f32 fpimm0), (MTC1 R0)>, ISA_MIPS1;
def : MipsPat<(f32 fpimm0neg), (FNEG_S (MTC1 R0))>, ISA_MIPS1;

def : MipsPat<(f32 (any_sint_to_fp GPR32Opnd:$src)),
              (PseudoCVT_S_W GPR32Opnd:$src)>;
let Predicates = [IsR5900] in {
  def : MipsPat<(MipsAnyTruncIntFP FGR32Opnd:$src),
                (CVT_W_S FGR32Opnd:$src)>, ISA_MIPS1;
}
def : MipsPat<(MipsAnyTruncIntFP FGR32Opnd:$src),
              (TRUNC_W_S FGR32Opnd:$src)>, ISA_MIPS2;
def : MipsPat<(MipsAnyTruncIntFP FGR32Opnd:$src),
              (PseudoTRUNC_W_S_M1 FGR32Opnd:$src)>, ISA_MIPS1_NOT_MIPS2;

def : MipsPat<(MipsMTC1_D64 GPR32Opnd:$src),
              (MTC1_D64 GPR32Opnd:$src)>, ISA_MIPS1, FGR_64;

def : MipsPat<(setlt (i32 (bitconvert (f32 (fpround AFGR64Opnd:$src)))), 0),
           (SLTi (MFHC1_D32 AFGR64Opnd:$src), 0)>,
           ISA_MIPS32R2, FGR_32;

def : MipsPat<(setlt (i32 (bitconvert (f32 (fpround FGR64Opnd:$src)))), 0),
          (SLTi (MFHC1_D64 FGR64Opnd:$src), 0)>,
          ISA_MIPS32R2, FGR_64;

def : MipsPat<(f64 (any_sint_to_fp GPR32Opnd:$src)),
              (PseudoCVT_D32_W GPR32Opnd:$src)>, FGR_32;
let AdditionalPredicates = [NotInMicroMips] in {
  def : MipsPat<(MipsAnyTruncIntFP AFGR64Opnd:$src),
                (TRUNC_W_D32 AFGR64Opnd:$src)>, ISA_MIPS2, FGR_32;
  def : MipsPat<(MipsAnyTruncIntFP AFGR64Opnd:$src),
                (PseudoTRUNC_W_D32_M1 AFGR64Opnd:$src)>, ISA_MIPS1_NOT_MIPS2,
        FGR_32;
  def : MipsPat<(f32 (any_fpround AFGR64Opnd:$src)),
                (CVT_S_D32 AFGR64Opnd:$src)>, ISA_MIPS1, FGR_32;
  def : MipsPat<(f64 (any_fpextend FGR32Opnd:$src)),
                (CVT_D32_S FGR32Opnd:$src)>, ISA_MIPS1, FGR_32;
}

def : MipsPat<(f64 fpimm0), (DMTC1 R0_64)>, ISA_MIPS3, GPR_64, FGR_64;
def : MipsPat<(f64 fpimm0neg), (FNEG_D64 (DMTC1 R0_64))>, ISA_MIPS3, GPR_64,
      FGR_64;

def : MipsPat<(f64 (MipsLoadF64Halves
                      (addr MemBase:$base0, iPTR:$offset0),
                      (addr MemBase:$base1, iPTR:$offset1))),
              (LOAD_AFGR64 MemBase:$base0, mem_simm16:$offset0,
                           MemBase:$base1, mem_simm16:$offset1)>, FGR_32;

def : MipsPat<(MipsStoreF64Halves AFGR64Opnd:$fd,
                                  (addr MemBase:$base0, iPTR:$offset0),
                                  (addr MemBase:$base1, iPTR:$offset1)),
              (STORE_AFGR64 AFGR64Opnd:$fd, MemBase:$base0, mem_simm16:$offset0,
                            MemBase:$base1, mem_simm16:$offset1)>, FGR_32;

def : MipsPat<(f64 (any_sint_to_fp GPR32Opnd:$src)), 
              (PseudoCVT_D64_W GPR32Opnd:$src)>, FGR_64;
def : MipsPat<(f32 (any_sint_to_fp GPR64Opnd:$src)),
              (EXTRACT_SUBREG (PseudoCVT_S_L GPR64Opnd:$src), sub_lo)>, FGR_64;
def : MipsPat<(f64 (any_sint_to_fp GPR64Opnd:$src)),
              (PseudoCVT_D64_L GPR64Opnd:$src)>, FGR_64;

def : MipsPat<(MipsAnyTruncIntFP FGR64Opnd:$src),
              (TRUNC_W_D64 FGR64Opnd:$src)>, ISA_MIPS2, FGR_64;
def : MipsPat<(MipsAnyTruncIntFP FGR32Opnd:$src),
              (TRUNC_L_S FGR32Opnd:$src)>, INSN_MIPS3_32R2, FGR_64;
def : MipsPat<(MipsAnyTruncIntFP FGR64Opnd:$src),
              (TRUNC_L_D64 FGR64Opnd:$src)>, INSN_MIPS3_32R2, FGR_64;

let AdditionalPredicates = [NotInMicroMips] in {
  def : MipsPat<(f32 (any_fpround FGR64Opnd:$src)),
                (CVT_S_D64 FGR64Opnd:$src)>, ISA_MIPS1, FGR_64;
  def : MipsPat<(f64 (any_fpextend FGR32Opnd:$src)),
                (CVT_D64_S FGR32Opnd:$src)>, ISA_MIPS1, FGR_64;
}

// To generate NMADD and NMSUB instructions when fneg node is present
class NMADD_NMSUB_PatFrag<SDPatternOperator OpNode>: PatFrag<(ops node:$fr, node:$fs, node:$ft),
          (fneg (OpNode (any_fmul node:$fs, node:$ft), node:$fr)),
          [{ return N->getFlags().hasNoNaNs(); }]>;
multiclass NMADD_NMSUB<Instruction Nmadd, Instruction Nmsub, RegisterOperand RC> {
  def : MipsPat<(NMADD_NMSUB_PatFrag<any_fadd> RC:$fr, RC:$fs, RC:$ft),
                (Nmadd RC:$fr, RC:$fs, RC:$ft)>;
  def : MipsPat<(NMADD_NMSUB_PatFrag<any_fsub> RC:$fr, RC:$fs, RC:$ft),
                (Nmsub RC:$fr, RC:$fs, RC:$ft)>;
}

let AdditionalPredicates = [HasMadd4, NotInMicroMips] in {
  defm : NMADD_NMSUB<NMADD_S, NMSUB_S, FGR32Opnd>,
         INSN_MIPS4_32R2_NOT_32R6_64R6;
  defm : NMADD_NMSUB<NMADD_D32, NMSUB_D32, AFGR64Opnd>,
         FGR_32, INSN_MIPS4_32R2_NOT_32R6_64R6;
  defm : NMADD_NMSUB<NMADD_D64, NMSUB_D64, FGR64Opnd>,
         FGR_64, INSN_MIPS4_32R2_NOT_32R6_64R6;
}

// Patterns for loads/stores with a reg+imm operand.
let AdditionalPredicates = [NotInMicroMips] in {
  let AddedComplexity = 40 in {
    def : LoadRegImmPat<LWC1, f32, load>, ISA_MIPS1;
    def : StoreRegImmPat<SWC1, f32>, ISA_MIPS1;

    def : LoadRegImmPat<LDC164, f64, load>, ISA_MIPS2, FGR_64;
    def : StoreRegImmPat<SDC164, f64>, ISA_MIPS2, FGR_64;

    def : LoadRegImmPat<LDC1, f64, load>, ISA_MIPS2, FGR_32;
    def : StoreRegImmPat<SDC1, f64>, ISA_MIPS2, FGR_32;
  }
}
