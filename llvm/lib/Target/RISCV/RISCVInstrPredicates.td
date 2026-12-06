//===-- RISCVInstrPredicates.td - Instruction Predicates ---*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file describes the RISC-V instruction predicates.
//
//===----------------------------------------------------------------------===//

// This predicate is true when the rs2 operand of vlse or vsse is x0, false
// otherwise.
// Note: in our pseudo RVV MachinInstr, rs2 is the fourth operand. However,
// it's the third operand of its MCInst form, so this predicate will not
// be triggered by llvm-mca, which checks against MCInst.
def VLDSX0Pred
    : AllOfSchedPreds<[FeatureSchedPredicate<TuneOptimizedZeroStrideLoad>,
                       MCSchedPredicate<CheckRegOperand<3, X0>>]>;

// This scheduling predicate is true when subtarget feature TuneHasSingleElementVecFP64
// is enabled.
def SingleElementVecFP64SchedPred : FeatureSchedPredicate<TuneHasSingleElementVecFP64>;

// This scheduling predicate is true when the subtarget is RV32 (i.e. Feature64Bit
// is not enabled).
def RV32SchedPred : NotSchedPred<FeatureSchedPredicate<Feature64Bit>>;

// Generates a switch statement over a list of opcodes. More efficient
// than CheckOpcode with longer opcode lists.
class OpcodeSwitchPredicate<string Name, list<Instruction> Opcodes>
    : TIIPredicate<Name,
                   MCOpcodeSwitchStatement<
                     [MCOpcodeSwitchCase<Opcodes, MCReturnStatement<TruePred>>],
                     MCReturnStatement<FalsePred>>>;

// Returns true if this is the sext.w pattern, addiw rd, rs1, 0.
def isSEXT_W
    : TIIPredicate<"isSEXT_W",
                   MCReturnStatement<CheckAll<[
                     CheckOpcode<[ADDIW]>,
                     CheckIsRegOperand<1>,
                     CheckImmOperand<2, 0>
                   ]>>>;

// Returns true if this is the zext.w pattern, adduw rd, rs1, x0.
def isZEXT_W
    : TIIPredicate<"isZEXT_W",
                   MCReturnStatement<CheckAll<[
                     CheckOpcode<[ADD_UW]>,
                     CheckIsRegOperand<1>,
                     CheckRegOperand<2, X0>
                   ]>>>;

// Returns true if this is the zext.b pattern, andi rd, rs1, 255.
def isZEXT_B
    : TIIPredicate<"isZEXT_B",
                   MCReturnStatement<CheckAll<[
                     CheckOpcode<[ANDI]>,
                     CheckIsRegOperand<1>,
                     CheckImmOperand<2, 255>
                   ]>>>;

def isSelectPseudo
    : OpcodeSwitchPredicate<"isSelectPseudo",
                            [
                              Select_GPR_Using_CC_GPR,
                              Select_GPR_Using_CC_Imm5_Zibi,
                              Select_GPR_Using_CC_SImm5_CV,
                              Select_GPRNoX0_Using_CC_SImm5NonZero_QC,
                              Select_GPRNoX0_Using_CC_UImm5NonZero_QC,
                              Select_GPRNoX0_Using_CC_SImm16NonZero_QC,
                              Select_GPRNoX0_Using_CC_UImm16NonZero_QC,
                              Select_GPR_Using_CC_UImmLog2XLen_NDS,
                              Select_GPR_Using_CC_UImm7_NDS,
                              Select_FPR16_Using_CC_GPR,
                              Select_FPR16INX_Using_CC_GPR,
                              Select_FPR32_Using_CC_GPR,
                              Select_FPR32INX_Using_CC_GPR,
                              Select_FPR64_Using_CC_GPR,
                              Select_FPR64INX_Using_CC_GPR,
                              Select_FPR64IN32X_Using_CC_GPR
                            ]>;

// Returns true if this is a vector configuration instruction.
def isVectorConfigInstr
    : OpcodeSwitchPredicate<"isVectorConfigInstr",
                            [
                              PseudoVSETVLI,
                              PseudoVSETVLIX0,
                              PseudoVSETVLIX0X0,
                              PseudoVSETIVLI,
                              PseudoSF_VSETTNT,
                              PseudoSF_VSETTNTX0,
                              PseudoSF_VSETTNTX0X0
                            ]>;

// Returns true if this is a PseudoSF_VSETTNT* instructions.
def isXSfmmVectorConfigTNInstr
    : TIIPredicate<"isXSfmmVectorConfigTNInstr",
                   MCReturnStatement<
                     CheckOpcode<[
                       PseudoSF_VSETTNT,
                       PseudoSF_VSETTNTX0,
                       PseudoSF_VSETTNTX0X0
                     ]>>>;

// Returns true if this is PseudoSF_VSETTM or PseudoSF_VSETTK.
def isXSfmmVectorConfigTMTKInstr
    : TIIPredicate<"isXSfmmVectorConfigTMTKInstr",
                   MCReturnStatement<
                     CheckOpcode<[
                       PseudoSF_VSETTM,
                       PseudoSF_VSETTK
                     ]>>>;

// Returns true if this is a XSfmm vector configuration instruction.
def isXSfmmVectorConfigInstr
    : OpcodeSwitchPredicate<"isXSfmmVectorConfigInstr",
                            [
                              PseudoSF_VSETTNT,
                              PseudoSF_VSETTNTX0,
                              PseudoSF_VSETTNTX0X0,
                              PseudoSF_VSETTM,
                              PseudoSF_VSETTK
                            ]>;

// Return true if this is 'vsetvli x0, x0, vtype' which preserves
// VL and only sets VTYPE.
def isVLPreservingConfig
    : TIIPredicate<"isVLPreservingConfig",
                   MCReturnStatement<CheckOpcode<[PseudoVSETVLIX0X0]>>>;

def isFloatScalarMoveOrScalarSplatInstr
    : OpcodeSwitchPredicate<"isFloatScalarMoveOrScalarSplatInstr",
                            !listflatten([
                              !instances<Pseudo>("^PseudoVFMV_S_F.*"),
                              !instances<Pseudo>("^PseudoVFMV_V_F.*")
                            ])>;

def isScalarExtractInstr
    : OpcodeSwitchPredicate<"isScalarExtractInstr",
                            !listflatten([
                              !instances<Pseudo>("^PseudoVMV_X_S.*"),
                              !instances<Pseudo>("^PseudoVFMV_F.*_S.*")
                            ])>;

def isScalarInsertInstr
    : OpcodeSwitchPredicate<"isScalarInsertInstr",
                            !listflatten([
                              !instances<Pseudo>("^PseudoVMV_S_X.*"),
                              !instances<Pseudo>("^PseudoVFMV_S_F.*")
                            ])>;

def isScalarSplatInstr
    : OpcodeSwitchPredicate<"isScalarSplatInstr",
                            !listflatten([
                              !instances<Pseudo>("^PseudoVMV_V_I.*"),
                              !instances<Pseudo>("^PseudoVMV_V_X.*"),
                              !instances<Pseudo>("^PseudoVFMV_V_F.*")
                            ])>;

def isVSlideInstr
    : OpcodeSwitchPredicate<"isVSlideInstr",
                            !listflatten([
                              !instances<Pseudo>("^PseudoVSLIDEDOWN_VX.*"),
                              !instances<Pseudo>("^PseudoVSLIDEDOWN_VI.*"),
                              !instances<Pseudo>("^PseudoVSLIDEUP_VX.*"),
                              !instances<Pseudo>("^PseudoVSLIDEUP_VI.*")
                            ])>;

// Returns true if this is an integer or floating-point vector comparison.
def isRVVCompare
    : OpcodeSwitchPredicate<"isRVVCompare",
                            !listflatten([
                              !instances<Pseudo>(
                                  "^PseudoVMS(EQ|NE|LTU?|LEU?|GTU?)_.*"),
                              !instances<Pseudo>(
                                  "^PseudoVMF(EQ|NE|LT|LE|GT|GE)(_ALT)?_.*")
                            ])>;

def isFaultOnlyFirstLoad
    : OpcodeSwitchPredicate<"isFaultOnlyFirstLoad",
                            !instances<Pseudo>(
                                "^PseudoVL(SEG[2-8])?E(8|16|32|64)FF_V.*")>;

def isLoadImmediate
    : TIIPredicate<"isLoadImmediate",
                   MCReturnStatement<CheckAll<[
                     CheckOpcode<[ADDI]>,
                     CheckRegOperand<1, X0>,
                     CheckIsImmOperand<2>
                   ]>>>;

def isNonZeroLoadImmediate
    : TIIPredicate<"isNonZeroLoadImmediate",
                   MCReturnStatement<CheckAll<[
                     CheckOpcode<[ADDI]>,
                     CheckRegOperand<1, X0>,
                     CheckIsImmOperand<2>,
                     CheckNot<CheckImmOperand<2, 0>>
                   ]>>>;

def isLPAD
    : TIIPredicate<"isLPAD",
                   MCReturnStatement<CheckAll<[
                     CheckOpcode<[AUIPC]>,
                     CheckRegOperand<0, X0>,
                   ]>>>;

def ignoresVXRM
    : TIIPredicate<"ignoresVXRM",
                   MCOpcodeSwitchStatement<
                     [MCOpcodeSwitchCase<
                        !listflatten([
                          !instances<Pseudo>("^PseudoVNCLIP_WI.*"),
                          !instances<Pseudo>("^PseudoVNCLIPU_WI.*")
                        ]),
                        MCReturnStatement<CheckImmOperand<3, 0>>>],
                      MCReturnStatement<FalsePred>>>;

// RVI Base Loads, only those using simm12(reg) for addressing
def isBaseLoad
    : OpcodeSwitchPredicate<"isBaseLoad",
                            [
                              LD,
                              LW,
                              LWU,
                              LH,
                              LHU,
                              LB,
                              LBU
                            ]>;

// RVI Base Stores, only those using simm12(reg) for addressing
def isBaseStore
    : OpcodeSwitchPredicate<"isBaseStore",
                            [
                              SD,
                              SW,
                              SH,
                              SB,
                            ]>;

// Xqcilo 26-bit offset Loads (qc.e.lb, qc.e.lbu, qc.e.lh, qc.e.lhu, qc.e.lw)
def isXqciloLoad
    : OpcodeSwitchPredicate<"isXqciloLoad",
                            [
                              QC_E_LB,
                              QC_E_LBU,
                              QC_E_LH,
                              QC_E_LHU,
                              QC_E_LW
                            ]>;

// Predicated Xqcilo 26-bit offset Loads
def isPredicatedXqciloLoad
    : OpcodeSwitchPredicate<"isPredicatedXqciloLoad",
                            [
                              PseudoCCQC_E_LB,
                              PseudoCCQC_E_LBU,
                              PseudoCCQC_E_LH,
                              PseudoCCQC_E_LHU,
                              PseudoCCQC_E_LW
                            ]>;

// Xqcilo 26-bit offset Stores (qc.e.sb, qc.e.sh, qc.e.sw)
def isXqciloStore
    : OpcodeSwitchPredicate<"isXqciloStore",
                            [
                              QC_E_SB,
                              QC_E_SH,
                              QC_E_SW
                            ]>;
