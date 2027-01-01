//==---- RISCVMacroFusionXQCI.td - Macro Fusions for XQCI -----*- tablegen-*-=//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// ===---------------------------------------------------------------------===//
// The following definitions describe macro fusion predicators applicable to
// Xqci instructions.

// Load Immediate Checker
defvar LoadImmPred = CheckAny<[
                       CheckAll<[
                         CheckOpcode<[ADDI]>,
                         CheckRegOperand<1, X0>
                       ]>,
                       CheckOpcode<[LUI, AUIPC, QC_E_LI, QC_LI]>,
                     ]>;

// This is like SimpleFusionPredicates with the following change:
// - It omits the condition that the second instruction must clobber its input
// - It allows the position of the dependency register to be customised in the
//   second instruction (`secondDepOpIdx`).
class XqciFusionPredicates<MCInstPredicate firstPred,
                           MCInstPredicate secondPred,
                           int secondDepOpIdx = 1,
                           list<FusionPredicate> prolog = [],
                           list<FusionPredicate> epilog = []> {
  list<FusionPredicate> Predicates =
    !listconcat(
      prolog,
      [
        SecondFusionPredicateWithMCInstPredicate<secondPred>,
        WildcardTrue,
        FirstFusionPredicateWithMCInstPredicate<firstPred>,
        OneUse,
        TieReg<0, secondDepOpIdx>,
      ],
      epilog);
}

// This is like `SimpleFusionFor`, but uses `XqciFusionPredicates`, and requires
// a RISCVFusionFeature rather than an arbtitrary SubtargetFeature.
//
// `secondDepOpIdx` is used for customising where the dependent register has to
// appear in the second instruction.
class XqciFusionFor<RISCVFusionFeature feature,
                    MCInstPredicate firstPred, MCInstPredicate secondPred,
                    int secondDepOpIdx = 1,
                    list<FusionPredicate> prolog = [],
                    list<FusionPredicate> epilog = []>
  : FusionFor<feature,
              XqciFusionPredicates<firstPred, secondPred, secondDepOpIdx, prolog,
                                   epilog>.Predicates>;

// Load Immediate followed by arithmetic/logic:
//   QC_E_LI rd1, imm
//   ADD rd2, rd1, rs2
def : XqciFusionFor<TuneMOVIMMALUXqciFusion,
                    LoadImmPred,
                    CheckOpcode<[
                      ADD, ADDI, SUB, MUL,
                      AND, ANDI, ANDN, QC_E_ANDI,
                      OR, ORI, ORN, QC_E_ORI,
                      XOR, XORI, XNOR, QC_E_XORI,
                      SLLI, SRLI, SRAI,
                      MAX, MAXU, MIN, MINU
                    ]>>;

// Load Immediate followed by load/store:
//   QC_E_LI rd1, imm
//   LW rd2, imm(rd1)
def : XqciFusionFor<TuneMOVIMMLoadStoreXqciFusion,
                    LoadImmPred,
                    CheckOpcode<[
                      LB, QC_E_LB, LBU, QC_E_LBU,
                      LH, QC_E_LH, LHU, QC_E_LHU,
                      LW, QC_E_LW,
                      SB, QC_E_SB,
                      SH, QC_E_SH,
                      SW, QC_E_SW
                    ]>>;

def : XqciFusionFor<TuneMOVIMMJumpXqciFusion,
                    LoadImmPred,
                    CheckOpcode<[
                      PseudoCALLIndirect, PseudoCALLIndirectX7,
                      PseudoTAILIndirect, PseudoTAILIndirectX7,
                      PseudoBRIND, PseudoBRINDX7
                    ]>,
                    secondDepOpIdx=0>;

// Indexed Load/Store fusion:
//   SH2ADD rd1, rs1, rs2
//   LW rd2, 0(rd1)
def : XqciFusionFor<TuneIndexedLoadStoreXqciFusion,
                    CheckOpcode<[ADD, SH1ADD, SH2ADD, SH3ADD, QC_SHLADD]>,
                    CheckAll<[
                      CheckOpcode<[LB, LBU, LH, LHU, LW, SB, SH, SW]>,
                      CheckImmOperand<2, 0>
                    ]>>;

// Fuse move/load-immediate followed by an instruction that updates its destination
//   ADDI rd1, rs1, 0
//   QC.MULIADD rd1, rd1(tied-def 0), rs2, imm
def : SimpleFusionFor<TuneMovAccXqciFusion,
                      CheckAny<[
                        // Both forms of copies
                        CheckAll<[
                          CheckOpcode<[ADDI]>,
                          CheckImmOperand<2, 0>,
                        ]>,
                        CheckOpcode<[COPY]>,
                        LoadImmPred
                      ]>,
                      CheckOpcode<[
                        QC_MULIADD,
                        QC_INSB, QC_INSBI, QC_INSBR, QC_INSBRI,
                        QC_INSBH, QC_INSBHR, QC_INSBPR, QC_INSBPRH,
                        QC_E_XORAI, QC_E_ORAI, QC_E_ANDAI, QC_E_ADDAI
                      ]>>;
