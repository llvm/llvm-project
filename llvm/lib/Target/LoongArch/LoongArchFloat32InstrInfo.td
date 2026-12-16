// LoongArchFloat32InstrInfo.td - Single-Precision Float instr --*- tablegen -*-
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file describes the basic single-precision floating-point instructions.
//
//===----------------------------------------------------------------------===//

def NotBoolXor : PatFrags<(ops node:$val),
                          [(xor node:$val, -1), (xor node:$val, 1)]>;

//===----------------------------------------------------------------------===//
// LoongArch specific DAG Nodes.
//===----------------------------------------------------------------------===//

def SDT_LoongArchMOVGR2FR_W
    : SDTypeProfile<1, 1, [SDTCisVT<0, f32>, SDTCisVT<1, i32>]>;
def SDT_LoongArchMOVGR2FR_W_LA64
    : SDTypeProfile<1, 1, [SDTCisVT<0, f32>, SDTCisVT<1, i64>]>;
def SDT_LoongArchMOVFR2GR_S_LA64
    : SDTypeProfile<1, 1, [SDTCisVT<0, i64>, SDTCisVT<1, f32>]>;
def SDT_LoongArchFTINT : SDTypeProfile<1, 1, [SDTCisFP<0>, SDTCisFP<1>]>;
def SDT_LoongArchFRECIPE : SDTypeProfile<1, 1, [SDTCisFP<0>, SDTCisFP<1>]>;
def SDT_LoongArchFRSQRTE : SDTypeProfile<1, 1, [SDTCisFP<0>, SDTCisFP<1>]>;
def SDT_LoongArchITOF : SDTypeProfile<1, 1, [SDTCisFP<0>, SDTCisSameAs<0, 1>]>;

// ISD::BRCOND is custom-lowered to LoongArchISD::BRCOND for floating-point
// comparisons to prevent recursive lowering.
def loongarch_brcond : SDNode<"LoongArchISD::BRCOND", SDTBrcond, [SDNPHasChain]>;

// FPR<->GPR transfer operations
def loongarch_movgr2fr_w
    : SDNode<"LoongArchISD::MOVGR2FR_W", SDT_LoongArchMOVGR2FR_W>;
def loongarch_movgr2fr_w_la64
    : SDNode<"LoongArchISD::MOVGR2FR_W_LA64", SDT_LoongArchMOVGR2FR_W_LA64>;
def loongarch_movfr2gr_s_la64
    : SDNode<"LoongArchISD::MOVFR2GR_S_LA64", SDT_LoongArchMOVFR2GR_S_LA64>;

def loongarch_ftint : SDNode<"LoongArchISD::FTINT", SDT_LoongArchFTINT>;
def loongarch_ftintrm : SDNode<"LoongArchISD::FTINTRM", SDT_LoongArchFTINT>;
def loongarch_ftintrp : SDNode<"LoongArchISD::FTINTRP", SDT_LoongArchFTINT>;
def loongarch_ftintrne : SDNode<"LoongArchISD::FTINTRNE", SDT_LoongArchFTINT>;
// Convert to an integer using the current rounding mode in FCSR.
def loongarch_ftint_current
    : SDNode<"LoongArchISD::FTINT_CURRENT", SDT_LoongArchFTINT>;

def loongarch_fscaleb : SDNode<"LoongArchISD::FSCALEB", SDTFPBinOp>;

// Floating point approximate reciprocal operation
def loongarch_frecipe : SDNode<"LoongArchISD::FRECIPE", SDT_LoongArchFRECIPE>;
def loongarch_frsqrte : SDNode<"LoongArchISD::FRSQRTE", SDT_LoongArchFRSQRTE>;
def loongarch_sitof : SDNode<"LoongArchISD::SITOF", SDT_LoongArchITOF>;

//===----------------------------------------------------------------------===//
// Instructions
//===----------------------------------------------------------------------===//

let Predicates = [HasBasicF] in {

// Arithmetic Operation Instructions
def FADD_S : FP_ALU_3R<0x01008000>,
             Sched<[WriteFADD, ReadFADD, ReadFADD]>;
def FSUB_S : FP_ALU_3R<0x01028000>,
             Sched<[WriteFADD, ReadFADD, ReadFADD]>;
def FMUL_S : FP_ALU_3R<0x01048000>,
             Sched<[WriteFMUL, ReadFMUL, ReadFMUL]>;
def FDIV_S : FP_ALU_3R<0x01068000>,
             Sched<[WriteFDIV32, ReadFDIV32, ReadFDIV32]>;
def FMADD_S  : FP_ALU_4R<0x08100000>,
               Sched<[WriteFMADD, ReadFMADD, ReadFMADD, ReadFMADD]>;
def FMSUB_S  : FP_ALU_4R<0x08500000>,
               Sched<[WriteFMADD, ReadFMADD, ReadFMADD, ReadFMADD]>;
def FNMADD_S : FP_ALU_4R<0x08900000>,
               Sched<[WriteFMADD, ReadFMADD, ReadFMADD, ReadFMADD]>;
def FNMSUB_S : FP_ALU_4R<0x08d00000>,
               Sched<[WriteFMADD, ReadFMADD, ReadFMADD, ReadFMADD]>;
def FMAX_S  : FP_ALU_3R<0x01088000>,
              Sched<[WriteFMinMax, ReadFMinMax, ReadFMinMax]>;
def FMIN_S  : FP_ALU_3R<0x010a8000>,
              Sched<[WriteFMinMax, ReadFMinMax, ReadFMinMax]>;
def FMAXA_S : FP_ALU_3R<0x010c8000>,
              Sched<[WriteFMinMax, ReadFMinMax, ReadFMinMax]>;
def FMINA_S : FP_ALU_3R<0x010e8000>,
              Sched<[WriteFMinMax, ReadFMinMax, ReadFMinMax]>;
def FABS_S   : FP_ALU_2R<0x01140400>,
               Sched<[WriteFABS, ReadFABS]>;
def FNEG_S   : FP_ALU_2R<0x01141400>,
               Sched<[WriteFNEG, ReadFNEG]>;
def FSQRT_S  : FP_ALU_2R<0x01144400>,
               Sched<[WriteFSQRT32, ReadFSQRT32]>;
def FRECIP_S : FP_ALU_2R<0x01145400>,
               Sched<[WriteFRECIP32, ReadFRECIP32]>;
def FRSQRT_S : FP_ALU_2R<0x01146400>,
               Sched<[WriteFRSQRT32, ReadFRSQRT32]>;
def FRECIPE_S : FP_ALU_2R<0x01147400>,
                Sched<[WriteFRECIPE, ReadFRECIPE]>;
def FRSQRTE_S : FP_ALU_2R<0x01148400>,
                Sched<[WriteFRSQRTE, ReadFRSQRTE]>;
let Predicates = [HasBasicF, IsLA64] in
def FSCALEB_S : FP_ALU_3R<0x01108000>,
                Sched<[WriteFSCALEB, ReadFSCALEB, ReadFSCALEB]>;
def FLOGB_S   : FP_ALU_2R<0x01142400>,
                Sched<[WriteFLOGB, ReadFLOGB]>;
def FCOPYSIGN_S : FP_ALU_3R<0x01128000>,
                  Sched<[WriteFCOPYSIGN, ReadFCOPYSIGN, ReadFCOPYSIGN]>;
def FCLASS_S  : FP_ALU_2R<0x01143400>,
                Sched<[WriteFCLASS, ReadFCLASS]>;


// Comparison Instructions
def FCMP_CAF_S  : FP_CMP<0x0c100000>,
                  Sched<[WriteFCMP, ReadFCMP, ReadFCMP]>;
def FCMP_CUN_S  : FP_CMP<0x0c140000>,
                  Sched<[WriteFCMP, ReadFCMP, ReadFCMP]>;
def FCMP_CEQ_S  : FP_CMP<0x0c120000>,
                  Sched<[WriteFCMP, ReadFCMP, ReadFCMP]>;
def FCMP_CUEQ_S : FP_CMP<0x0c160000>,
                  Sched<[WriteFCMP, ReadFCMP, ReadFCMP]>;
def FCMP_CLT_S  : FP_CMP<0x0c110000>,
                  Sched<[WriteFCMP, ReadFCMP, ReadFCMP]>;
def FCMP_CULT_S : FP_CMP<0x0c150000>,
                  Sched<[WriteFCMP, ReadFCMP, ReadFCMP]>;
def FCMP_CLE_S  : FP_CMP<0x0c130000>,
                  Sched<[WriteFCMP, ReadFCMP, ReadFCMP]>;
def FCMP_CULE_S : FP_CMP<0x0c170000>,
                  Sched<[WriteFCMP, ReadFCMP, ReadFCMP]>;
def FCMP_CNE_S  : FP_CMP<0x0c180000>,
                  Sched<[WriteFCMP, ReadFCMP, ReadFCMP]>;
def FCMP_COR_S  : FP_CMP<0x0c1a0000>,
                  Sched<[WriteFCMP, ReadFCMP, ReadFCMP]>;
def FCMP_CUNE_S : FP_CMP<0x0c1c0000>,
                  Sched<[WriteFCMP, ReadFCMP, ReadFCMP]>;
def FCMP_SAF_S  : FP_CMP<0x0c108000>,
                  Sched<[WriteFCMP, ReadFCMP, ReadFCMP]>;
def FCMP_SUN_S  : FP_CMP<0x0c148000>,
                  Sched<[WriteFCMP, ReadFCMP, ReadFCMP]>;
def FCMP_SEQ_S  : FP_CMP<0x0c128000>,
                  Sched<[WriteFCMP, ReadFCMP, ReadFCMP]>;
def FCMP_SUEQ_S : FP_CMP<0x0c168000>,
                  Sched<[WriteFCMP, ReadFCMP, ReadFCMP]>;
def FCMP_SLT_S  : FP_CMP<0x0c118000>,
                  Sched<[WriteFCMP, ReadFCMP, ReadFCMP]>;
def FCMP_SULT_S : FP_CMP<0x0c158000>,
                  Sched<[WriteFCMP, ReadFCMP, ReadFCMP]>;
def FCMP_SLE_S  : FP_CMP<0x0c138000>,
                  Sched<[WriteFCMP, ReadFCMP, ReadFCMP]>;
def FCMP_SULE_S : FP_CMP<0x0c178000>,
                  Sched<[WriteFCMP, ReadFCMP, ReadFCMP]>;
def FCMP_SNE_S  : FP_CMP<0x0c188000>,
                  Sched<[WriteFCMP, ReadFCMP, ReadFCMP]>;
def FCMP_SOR_S  : FP_CMP<0x0c1a8000>,
                  Sched<[WriteFCMP, ReadFCMP, ReadFCMP]>;
def FCMP_SUNE_S : FP_CMP<0x0c1c8000>,
                  Sched<[WriteFCMP, ReadFCMP, ReadFCMP]>;

// Conversion Instructions
def FFINT_S_W    : FP_CONV<0x011d1000>,
                   Sched<[WriteFCvtStoW, ReadFCvtStoW]>;
def FTINT_W_S    : FP_CONV<0x011b0400>,
                   Sched<[WriteFCvtWtoS, ReadFCvtWtoS]>;
def FTINTRM_W_S  : FP_CONV<0x011a0400>,
                   Sched<[WriteFCvtWtoS_RM, ReadFCvtWtoS_RM]>;
def FTINTRP_W_S  : FP_CONV<0x011a4400>,
                   Sched<[WriteFCvtWtoS_RP, ReadFCvtWtoS_RP]>;
def FTINTRZ_W_S  : FP_CONV<0x011a8400>,
                   Sched<[WriteFCvtWtoS_RZ, ReadFCvtWtoS_RZ]>;
def FTINTRNE_W_S : FP_CONV<0x011ac400>,
                   Sched<[WriteFCvtWtoS_RNE, ReadFCvtWtoS_RNE]>;
def FRINT_S      : FP_CONV<0x011e4400>,
                   Sched<[WriteFCvtFStoIS, ReadFCvtFStoIS]>;

// Move Instructions
def FSEL_xS    : FP_SEL<0x0d000000>,
                 Sched<[WriteFSEL, ReadFSEL, ReadFSEL, ReadFSEL]>;
let isMoveReg = 1 in
def FMOV_S     : FP_MOV<0x01149400>,
                 Sched<[WriteFMovS, ReadFMovS]>;
def MOVGR2FR_W : FP_MOV<0x0114a400, FPR32, GPR>,
                 Sched<[WriteFMovGRtoFRW, ReadFMovGRtoFRW]>;
def MOVFR2GR_S : FP_MOV<0x0114b400, GPR, FPR32>,
                 Sched<[WriteFMovFRtoGRS, ReadFMovFRtoGRS]>;
let hasSideEffects = 1 in {
def MOVGR2FCSR : FP_MOV<0x0114c000, FCSR, GPR>,
                 Sched<[WriteFMovGRtoFCSR, ReadFMovGRtoFCSR]>;
def MOVFCSR2GR : FP_MOV<0x0114c800, GPR, FCSR>,
                 Sched<[WriteFMovFCSRtoGR, ReadFMovFCSRtoGR]>;
} // hasSideEffects = 1
def MOVFR2CF_xS : FP_MOV<0x0114d000, CFR, FPR32>,
                  Sched<[WriteFMoveFRtoCF, ReadFMoveFRtoCF]>;
def MOVCF2FR_xS : FP_MOV<0x0114d400, FPR32, CFR>,
                  Sched<[WriteFMoveCFtoFR, ReadFMoveCFtoFR]>;
def MOVGR2CF    : FP_MOV<0x0114d800, CFR, GPR>,
                  Sched<[WriteFMoveGRtoCF, ReadFMoveGRtoCF]>;
def MOVCF2GR    : FP_MOV<0x0114dc00, GPR, CFR>,
                  Sched<[WriteFMoveCFtoGR, ReadFMoveCFtoGR]>;

// Branch Instructions
def BCEQZ : FP_BRANCH<0x48000000>,
            Sched<[WriteFJump, ReadFJump]>;
def BCNEZ : FP_BRANCH<0x48000100>,
            Sched<[WriteFJump, ReadFJump]>;

// Common Memory Access Instructions
def FLD_S : FP_LOAD_2RI12<0x2b000000>,
            Sched<[WriteFLD, ReadFMemBase]>;
def FST_S : FP_STORE_2RI12<0x2b400000>,
            Sched<[WriteFST, ReadFSTData, ReadFMemBase]>;
def FLDX_S : FP_LOAD_3R<0x38300000>,
             Sched<[WriteFLDX, ReadFMemBase, ReadFMemOffset]>;
def FSTX_S : FP_STORE_3R<0x38380000>,
             Sched<[WriteFSTX, ReadFSTData, ReadFMemBase, ReadFMemOffset]>;

// Bound Check Memory Access Instructions
def FLDGT_S : FP_LOAD_3R<0x38740000>,
              Sched<[WriteFLDGT, ReadFMemBase, ReadFMemCmp]>;
def FLDLE_S : FP_LOAD_3R<0x38750000>,
              Sched<[WriteFLDLE, ReadFMemBase, ReadFMemCmp]>;
def FSTGT_S : FP_STORE_3R<0x38760000>,
              Sched<[WriteFSTGT, ReadFSTData, ReadFMemBase, ReadFMemCmp]>;
def FSTLE_S : FP_STORE_3R<0x38770000>,
              Sched<[WriteFSTLE, ReadFSTData, ReadFMemBase, ReadFMemCmp]>;

// Pseudo instructions for spill/reload CFRs.
let hasSideEffects = 0, mayLoad = 0, mayStore = 1 in
def PseudoST_CFR : Pseudo<(outs),
                          (ins CFR:$ccd, GPR:$rj, grlenimm:$imm)>,
                   Sched<[WritePseudo, ReadPseudo, ReadPseudo]>;
let hasSideEffects = 0, mayLoad = 1, mayStore = 0 in
def PseudoLD_CFR : Pseudo<(outs CFR:$ccd),
                          (ins GPR:$rj, grlenimm:$imm)>,
                   Sched<[WritePseudo, ReadPseudo]>;

// SET_CFR_{FALSE,TRUE}
// These instructions are defined in order to avoid expensive check error if
// regular instruction patterns are used.
// fcmp.caf.s $dst, $fa0, $fa0
def SET_CFR_FALSE : SET_CFR<0x0c100000, "fcmp.caf.s">,
                    Sched<[WriteFCMP, ReadFCMP, ReadFCMP]>;
// fcmp.cueq.s $dst, $fa0, $fa0
def SET_CFR_TRUE  : SET_CFR<0x0c160000, "fcmp.cueq.s">,
                    Sched<[WriteFCMP, ReadFCMP, ReadFCMP]>;

// Pseudo instruction for copying CFRs.
def PseudoCopyCFR : Pseudo<(outs CFR:$dst), (ins CFR:$src)>,
                    Sched<[WritePseudo, ReadPseudo]> {
  let mayLoad = 0;
  let mayStore = 0;
  let hasSideEffects = 0;
  let Size = 12;
}

} // Predicates = [HasBasicF]

//===----------------------------------------------------------------------===//
// Pseudo-instructions and codegen patterns
//===----------------------------------------------------------------------===//

/// Generic pattern classes

class PatFpr<SDPatternOperator OpNode, LAInst Inst, RegisterClass RegTy>
    : Pat<(OpNode RegTy:$fj), (Inst $fj)>;
class PatFprFpr<SDPatternOperator OpNode, LAInst Inst, RegisterClass RegTy>
    : Pat<(OpNode RegTy:$fj, RegTy:$fk), (Inst $fj, $fk)>;

let Predicates = [HasBasicF] in {

/// Float arithmetic operations

def : PatFprFpr<fadd, FADD_S, FPR32>;
def : PatFprFpr<fsub, FSUB_S, FPR32>;
def : PatFprFpr<fmul, FMUL_S, FPR32>;
def : PatFprFpr<fdiv, FDIV_S, FPR32>;
def : PatFprFpr<fcopysign, FCOPYSIGN_S, FPR32>;
def : PatFprFpr<fmaxnum_ieee, FMAX_S, FPR32>;
def : PatFprFpr<fmaxnum, FMAX_S, FPR32>;
def : PatFprFpr<fminnum_ieee, FMIN_S, FPR32>;
def : PatFprFpr<fminnum, FMIN_S, FPR32>;
def : PatFpr<fneg, FNEG_S, FPR32>;
def : PatFpr<fabs, FABS_S, FPR32>;
def : PatFpr<fsqrt, FSQRT_S, FPR32>;
def : Pat<(fdiv fpimm1, (fsqrt FPR32:$fj)), (FRSQRT_S FPR32:$fj)>;
let Predicates = [HasBasicF, IsLA64] in {
def : Pat<(fdiv (loongarch_movgr2fr_w_la64 (i64 1065353216)), (fsqrt FPR32:$fj)),
          (FRSQRT_S FPR32:$fj)>;
} // Predicates = [HasBasicF, IsLA64]
let Predicates = [HasBasicF, IsLA32] in {
def : Pat<(fdiv (bitconvert (i32 1065353216)), (fsqrt FPR32:$fj)),
          (FRSQRT_S FPR32:$fj)>;
} // Predicates = [HasBasicF, IsLA32]
def : Pat<(fcanonicalize FPR32:$fj), (FMAX_S $fj, $fj)>;
def : Pat<(is_fpclass FPR32:$fj, (i32 timm:$mask)),
          (SLTU R0, (ANDI (MOVFR2GR_S (FCLASS_S FPR32:$fj)),
                          (to_fclass_mask timm:$mask)))>;

/// Setcc

// Match non-signaling comparison

class PatFPSetcc<CondCode cc, LAInst CmpInst, RegisterClass RegTy>
    : Pat<(any_fsetcc RegTy:$fj, RegTy:$fk, cc),
          (CmpInst RegTy:$fj, RegTy:$fk)>;
// SETOGT/SETOGE/SETUGT/SETUGE/SETGE/SETNE/SETGT will expand into
// SETOLT/SETOLE/SETULT/SETULE/SETLE/SETEQ/SETLT.
def : PatFPSetcc<SETOEQ, FCMP_CEQ_S,  FPR32>;
def : PatFPSetcc<SETEQ,  FCMP_CEQ_S,  FPR32>;
def : PatFPSetcc<SETOLT, FCMP_CLT_S,  FPR32>;
def : PatFPSetcc<SETOLE, FCMP_CLE_S,  FPR32>;
def : PatFPSetcc<SETLE,  FCMP_CLE_S,  FPR32>;
def : PatFPSetcc<SETONE, FCMP_CNE_S,  FPR32>;
def : PatFPSetcc<SETO,   FCMP_COR_S,  FPR32>;
def : PatFPSetcc<SETUEQ, FCMP_CUEQ_S, FPR32>;
def : PatFPSetcc<SETULT, FCMP_CULT_S, FPR32>;
def : PatFPSetcc<SETULE, FCMP_CULE_S, FPR32>;
def : PatFPSetcc<SETUNE, FCMP_CUNE_S, FPR32>;
def : PatFPSetcc<SETUO,  FCMP_CUN_S,  FPR32>;
def : PatFPSetcc<SETLT,  FCMP_CLT_S,  FPR32>;

def : Pat<(loongarch_brcond (GRLenVT 0), bb:$imm21), (BNEZ R0, bb:$imm21)>;
def : Pat<(loongarch_brcond (GRLenVT 1), bb:$imm21), (BEQZ R0, bb:$imm21)>;

multiclass PatFPBrcond<CondCode cc, LAInst CmpInst, RegisterClass RegTy> {
  def : Pat<(loongarch_brcond (NotBoolXor (GRLenVT (setcc RegTy:$fj, RegTy:$fk, cc))),
                              bb:$imm21),
            (BCEQZ (CmpInst RegTy:$fj, RegTy:$fk), bb:$imm21)>;
  def : Pat<(loongarch_brcond (GRLenVT (setcc RegTy:$fj, RegTy:$fk, cc)), bb:$imm21),
            (BCNEZ (CmpInst RegTy:$fj, RegTy:$fk), bb:$imm21)>;
}

defm : PatFPBrcond<SETOEQ, FCMP_CEQ_S, FPR32>;
defm : PatFPBrcond<SETEQ , FCMP_CEQ_S, FPR32>;
defm : PatFPBrcond<SETOLT, FCMP_CLT_S, FPR32>;
defm : PatFPBrcond<SETOLE, FCMP_CLE_S, FPR32>;
defm : PatFPBrcond<SETLE,  FCMP_CLE_S, FPR32>;
defm : PatFPBrcond<SETONE, FCMP_CNE_S, FPR32>;
defm : PatFPBrcond<SETO,   FCMP_COR_S, FPR32>;
defm : PatFPBrcond<SETUEQ, FCMP_CUEQ_S, FPR32>;
defm : PatFPBrcond<SETULT, FCMP_CULT_S, FPR32>;
defm : PatFPBrcond<SETULE, FCMP_CULE_S, FPR32>;
defm : PatFPBrcond<SETUNE, FCMP_CUNE_S, FPR32>;
defm : PatFPBrcond<SETUO,  FCMP_CUN_S, FPR32>;
defm : PatFPBrcond<SETLT,  FCMP_CLT_S, FPR32>;

// Match signaling comparison

class PatStrictFsetccs<CondCode cc, LAInst CmpInst, RegisterClass RegTy>
    : Pat<(strict_fsetccs RegTy:$fj, RegTy:$fk, cc),
          (CmpInst RegTy:$fj, RegTy:$fk)>;
def : PatStrictFsetccs<SETOEQ, FCMP_SEQ_S,  FPR32>;
def : PatStrictFsetccs<SETOLT, FCMP_SLT_S,  FPR32>;
def : PatStrictFsetccs<SETOLE, FCMP_SLE_S,  FPR32>;
def : PatStrictFsetccs<SETONE, FCMP_SNE_S,  FPR32>;
def : PatStrictFsetccs<SETO,   FCMP_SOR_S,  FPR32>;
def : PatStrictFsetccs<SETUEQ, FCMP_SUEQ_S, FPR32>;
def : PatStrictFsetccs<SETULT, FCMP_SULT_S, FPR32>;
def : PatStrictFsetccs<SETULE, FCMP_SULE_S, FPR32>;
def : PatStrictFsetccs<SETUNE, FCMP_SUNE_S, FPR32>;
def : PatStrictFsetccs<SETUO,  FCMP_SUN_S,  FPR32>;
def : PatStrictFsetccs<SETLT,  FCMP_SLT_S,  FPR32>;

/// Select

def : Pat<(select CFR:$cc, FPR32:$fk, FPR32:$fj),
          (FSEL_xS FPR32:$fj, FPR32:$fk, CFR:$cc)>;

/// Selectcc

class PatFPSelectcc<CondCode cc, LAInst CmpInst, LAInst SelInst,
                    RegisterClass RegTy>
    : Pat<(select (GRLenVT (setcc RegTy:$a, RegTy:$b, cc)), RegTy:$t, RegTy:$f),
          (SelInst RegTy:$f, RegTy:$t, (CmpInst RegTy:$a, RegTy:$b))>;
def : PatFPSelectcc<SETOEQ, FCMP_CEQ_S,  FSEL_xS, FPR32>;
def : PatFPSelectcc<SETOLT, FCMP_CLT_S,  FSEL_xS, FPR32>;
def : PatFPSelectcc<SETOLE, FCMP_CLE_S,  FSEL_xS, FPR32>;
def : PatFPSelectcc<SETONE, FCMP_CNE_S,  FSEL_xS, FPR32>;
def : PatFPSelectcc<SETO,   FCMP_COR_S,  FSEL_xS, FPR32>;
def : PatFPSelectcc<SETUEQ, FCMP_CUEQ_S, FSEL_xS, FPR32>;
def : PatFPSelectcc<SETULT, FCMP_CULT_S, FSEL_xS, FPR32>;
def : PatFPSelectcc<SETULE, FCMP_CULE_S, FSEL_xS, FPR32>;
def : PatFPSelectcc<SETUNE, FCMP_CUNE_S, FSEL_xS, FPR32>;
def : PatFPSelectcc<SETUO,  FCMP_CUN_S,  FSEL_xS, FPR32>;

/// Loads

defm : LdPat<load, FLD_S, f32>;
def : RegRegLdPat<load, FLDX_S, f32>;

/// Stores

defm : StPat<store, FST_S, FPR32, f32>;
def : RegRegStPat<store, FSTX_S, FPR32, f32>;

/// Floating point constants

def : Pat<(f32 fpimm0), (MOVGR2FR_W R0)>;
def : Pat<(f32 fpimm0neg), (FNEG_S (MOVGR2FR_W R0))>;
def : Pat<(f32 fpimm1), (FFINT_S_W (MOVGR2FR_W (ADDI_W R0, 1)))>;

let Predicates = [HasBasicF, IsLA64] in
def : Pat<(loongarch_fscaleb FPR32:$src, FPR32:$exp),
          (FSCALEB_S FPR32:$src, FPR32:$exp)>;

// FP Conversion
def : Pat<(loongarch_ftint FPR32:$src), (FTINTRZ_W_S FPR32:$src)>;
def : Pat<(loongarch_ftintrm FPR32:$src), (FTINTRM_W_S FPR32:$src)>;
def : Pat<(loongarch_ftintrp FPR32:$src), (FTINTRP_W_S FPR32:$src)>;
def : Pat<(loongarch_ftintrne FPR32:$src), (FTINTRNE_W_S FPR32:$src)>;
def : Pat<(loongarch_ftint_current FPR32:$src), (FTINT_W_S FPR32:$src)>;

// FP reciprocal operation
def : Pat<(fdiv fpimm1, FPR32:$src), (FRECIP_S $src)>;
let Predicates = [HasBasicF, IsLA64] in {
def : Pat<(fdiv (loongarch_movgr2fr_w_la64 (i64 1065353216)), FPR32:$src),
          (FRECIP_S $src)>;
} // Predicates = [HasBasicF, IsLA64]
let Predicates = [HasBasicF, IsLA32] in {
def : Pat<(fdiv (bitconvert (i32 1065353216)), FPR32:$src),
          (FRECIP_S $src)>;
} // Predicates = [HasBasicF, IsLA32]

let Predicates = [HasFrecipe] in {
// FP approximate reciprocal operation
def : Pat<(int_loongarch_frecipe_s FPR32:$src), (FRECIPE_S FPR32:$src)>;
def : Pat<(int_loongarch_frsqrte_s FPR32:$src), (FRSQRTE_S FPR32:$src)>;
def : Pat<(loongarch_frecipe FPR32:$src), (FRECIPE_S FPR32:$src)>;
def : Pat<(loongarch_frsqrte FPR32:$src), (FRSQRTE_S FPR32:$src)>;
}

// fmadd.s: fj * fk + fa
def : Pat<(fma FPR32:$fj, FPR32:$fk, FPR32:$fa), (FMADD_S $fj, $fk, $fa)>;

// fmsub.s: fj * fk - fa
def : Pat<(fma FPR32:$fj, FPR32:$fk, (fneg FPR32:$fa)),
          (FMSUB_S FPR32:$fj, FPR32:$fk, FPR32:$fa)>;

// fnmadd.s: -(fj * fk + fa)
def : Pat<(fneg (fma FPR32:$fj, FPR32:$fk, FPR32:$fa)),
          (FNMADD_S FPR32:$fj, FPR32:$fk, FPR32:$fa)>;

// fnmadd.s: -fj * fk - fa (the nsz flag on the FMA)
def : Pat<(fma_nsz (fneg FPR32:$fj), FPR32:$fk, (fneg FPR32:$fa)),
          (FNMADD_S FPR32:$fj, FPR32:$fk, FPR32:$fa)>;

// fnmsub.s: -(fj * fk - fa)
def : Pat<(fneg (fma FPR32:$fj, FPR32:$fk, (fneg FPR32:$fa))),
          (FNMSUB_S FPR32:$fj, FPR32:$fk, FPR32:$fa)>;

// fnmsub.s: -fj * fk + fa (the nsz flag on the FMA)
def : Pat<(fma_nsz (fneg FPR32:$fj), FPR32:$fk, FPR32:$fa),
          (FNMSUB_S FPR32:$fj, FPR32:$fk, FPR32:$fa)>;

// ffint.s.w
def : Pat<(loongarch_sitof FPR32:$fj), (FFINT_S_W FPR32:$fj)>;
} // Predicates = [HasBasicF]

let Predicates = [HasBasicF, IsLA64] in {
// GPR -> FPR
def : Pat<(loongarch_movgr2fr_w_la64 GPR:$src), (MOVGR2FR_W GPR:$src)>;
// FPR -> GPR
def : Pat<(loongarch_movfr2gr_s_la64 FPR32:$src),
          (MOVFR2GR_S FPR32:$src)>;
// int -> f32
def : Pat<(f32 (sint_to_fp (i64 (sexti32 (i64 GPR:$src))))),
          (FFINT_S_W (MOVGR2FR_W GPR:$src))>;
// uint -> f32
def : Pat<(f32 (uint_to_fp (i64 (sexti32 (i64 GPR:$src))))),
          (FFINT_S_W (MOVGR2FR_W GPR:$src))>;
} // Predicates = [HasBasicF, IsLA64]

// FP Rounding
let Predicates = [HasBasicF, IsLA64] in {
def : PatFpr<frint, FRINT_S, FPR32>;
} // Predicates = [HasBasicF, IsLA64]

let Predicates = [HasBasicF, IsLA32] in {
// GPR -> FPR
def : Pat<(bitconvert (i32 GPR:$src)), (MOVGR2FR_W GPR:$src)>;
def : Pat<(loongarch_movgr2fr_w (i32 GPR:$src)), (MOVGR2FR_W GPR:$src)>;
// FPR -> GPR
def : Pat<(i32 (bitconvert FPR32:$src)), (MOVFR2GR_S FPR32:$src)>;
// int -> f32
def : Pat<(f32 (sint_to_fp (i32 GPR:$src))), (FFINT_S_W (MOVGR2FR_W GPR:$src))>;
} // Predicates = [HasBasicF, IsLA32]
