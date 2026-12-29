//===-- RISCVInstrGISel.td - RISC-V GISel target pseudos ----*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
/// \file
// RISC-V GlobalISel target pseudo instruction definitions. This is kept
// separately from the other tablegen files for organizational purposes, but
// share the same infrastructure.
//
//===----------------------------------------------------------------------===//

class RISCVGenericInstruction : GenericInstruction {
  let Namespace = "RISCV";
}

// Pseudo equivalent to a RISCVISD::SRAW.
def G_SRAW : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$src1, type0:$src2);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_SRAW, riscv_sraw>;

// Pseudo equivalent to a RISCVISD::SRLW.
def G_SRLW : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$src1, type0:$src2);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_SRLW, riscv_srlw>;

// Pseudo equivalent to a RISCVISD::SLLW.
def G_SLLW : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$src1, type0:$src2);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_SLLW, riscv_sllw>;

// Pseudo equivalent to a RISCVISD::DIVW.
def G_DIVW : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$src1, type0:$src2);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_DIVW, riscv_divw>;

// Pseudo equivalent to a RISCVISD::DIVUW.
def G_DIVUW : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$src1, type0:$src2);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_DIVUW, riscv_divuw>;

// Pseudo equivalent to a RISCVISD::REMUW.
def G_REMUW : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$src1, type0:$src2);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_REMUW, riscv_remuw>;

// Pseudo equivalent to a RISCVISD::RORW.
def G_RORW : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$src1, type0:$src2);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_RORW, riscv_rorw>;

// Pseudo equivalent to a RISCVISD::ROLW.
def G_ROLW : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$src1, type0:$src2);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_ROLW, riscv_rolw>;

// Pseudo equivalent to a RISCVISD::BREV8.
def G_BREV8 : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$src);
  let hasSideEffects = false;
}

def : GINodeEquiv<G_BREV8, riscv_brev8>;

// Pseudo equivalent to a RISCVISD::ORC_B.
def G_ORC_B : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$src);
  let hasSideEffects = false;
}

def : GINodeEquiv<G_ORC_B, riscv_orc_b>;

// Pseudo equivalent to a RISCVISD::CLZW.
def G_CLZW : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$src);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_CLZW, riscv_clzw>;

// Pseudo equivalent to a RISCVISD::CTZW.
def G_CTZW : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$src);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_CTZW, riscv_ctzw>;

// Pseudo equivalent to a RISCVISD::FCVT_W_RV64.
def G_FCVT_W_RV64 : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type1:$src, untyped_imm_0:$frm);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_FCVT_W_RV64, riscv_fcvt_w_rv64>;

// Pseudo equivalent to a RISCVISD::FCVT_WU_RV64.
def G_FCVT_WU_RV64 : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type1:$src, untyped_imm_0:$frm);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_FCVT_WU_RV64, riscv_fcvt_wu_rv64>;

// Pseudo equivalent to a RISCVISD::FCVT_X. Corresponds to fcvt.w(u).* on RV32
// and fcvt.l(u).* on RV64. Saturates out-of-range inputs. Rounding mode is
// passed as an untyped immediate using the RISCVFPRndMode enum.
def G_FCVT_X : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type1:$src, untyped_imm_0:$frm);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_FCVT_X, riscv_fcvt_x>;

// Pseudo equivalent to a RISCVISD::FCVT_XU. Corresponds to fcvt.wu.* on RV32
// and fcvt.lu.* on RV64. Saturates out-of-range inputs. Rounding mode is
// passed as an untyped immediate using the RISCVFPRndMode enum.
def G_FCVT_XU : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type1:$src, untyped_imm_0:$frm);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_FCVT_XU, riscv_fcvt_xu>;

// Pseudo equivalent to a RISCVISD::FROUND. Rounds $src to an integer in the
// same FP format. $max is the largest integer that can be represented exactly
// in that format; values at least that large, and NaN, are passed through
// unchanged. Rounding mode is passed as an untyped immediate using the
// RISCVFPRndMode enum. Expanded by emitFROUND, shared with SelectionDAG.
def G_FROUND : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$src, type0:$max, untyped_imm_0:$frm);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_FROUND, riscv_fround>;

// Pseudo equivalent to a RISCVISD::FCLASS.
def G_FCLASS : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type1:$src);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_FCLASS, riscv_fclass>;

// Pseudo equivalent to a RISCVISD::READ_VLENB.
def G_READ_VLENB : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_READ_VLENB, riscv_read_vlenb>;

// Pseudo equivalent to a RISCVISD::VMCLR_VL
def G_VMCLR_VL : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type1:$vl);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_VMCLR_VL, riscv_vmclr_vl>;

// Pseudo equivalent to a RISCVISD::VMSET_VL
def G_VMSET_VL : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type1:$vl);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_VMSET_VL, riscv_vmset_vl>;

// Pseudo equivalent to a RISCVISD::VSLIDEDOWN_VL
def G_VSLIDEDOWN_VL : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$merge, type0:$vec, type1:$idx, type2:$mask,
                       type1:$vl, type1:$policy);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_VSLIDEDOWN_VL, riscv_slidedown_vl>;

// Pseudo equivalent to a RISCVISD::VSLIDE1DOWN_VL
def G_VSLIDE1DOWN_VL : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$passthru, type0:$vec, type1:$scalar,
                       type2:$mask, type1:$vl);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_VSLIDE1DOWN_VL, riscv_slide1down_vl>;

// Pseudo equivalent to a RISCVISD::VMV_V_V_VL
def G_VMV_V_V_VL : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$passthru, type0:$vec, type1:$vl);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_VMV_V_V_VL, riscv_vmv_v_v_vl>;

// Pseudo equivalent to a RISCVISD::VMV_V_X_VL
def G_VMV_V_X_VL : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$passthru, type1:$scalar, type1:$vl);
  let hasSideEffects = false;
  let GISelMatchGenericTypes = true;
}
def : GINodeEquiv<G_VMV_V_X_VL, riscv_vmv_v_x_vl>;

// Pseudo equivalent to a RISCVISD::VFMV_V_F_VL
def G_VFMV_V_F_VL : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$passthru, type1:$scalar, type2:$vl);
  let hasSideEffects = false;
  let GISelMatchGenericTypes = true;
}
def : GINodeEquiv<G_VFMV_V_F_VL, riscv_vfmv_v_f_vl>;

// Pseudo equivalent to a RISCVISD::VMV_X_S
def G_VMV_X_S : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type1:$vec);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_VMV_X_S, riscv_vmv_x_s>;

// Pseudo equivalent to a RISCVISD::VFIRST_VL
def G_VFIRST_VL : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type1:$vec, type1:$mask, type0:$vl);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_VFIRST_VL, riscv_vfirst_vl>;

// Pseudo equivalent to a RISCVISD::VMV_S_X_VL
def G_VMV_S_X_VL : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$passthru, type1:$scalar, type2:$vl);
  let hasSideEffects = false;
  let GISelMatchGenericTypes = true;
}
def : GINodeEquiv<G_VMV_S_X_VL, riscv_vmv_s_x_vl>;

// Pseudo equivalent to a RISCVISD::VFMV_S_F_VL
def G_VFMV_S_F_VL : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$passthru, type1:$scalar, type2:$vl);
  let hasSideEffects = false;
  let GISelMatchGenericTypes = true;
}
def : GINodeEquiv<G_VFMV_S_F_VL, riscv_vfmv_s_f_vl>;

// Pseudo equivalent to a RISCVISD::VSLIDEUP_VL
def G_VSLIDEUP_VL : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$merge, type0:$vec, type1:$idx, type2:$mask,
                       type3:$vl, type4:$policy);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_VSLIDEUP_VL, riscv_slideup_vl>;

// Pseudo equivalent to a RISCVISD::FP_EXTEND_VL
def G_FPEXTEND_VL : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type1:$src, type2:$mask, type3:$vl);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_FPEXTEND_VL, riscv_fpextend_vl>;

// Pseudo equivalent to a RISCVISD::FP_ROUND_VL
def G_FPROUND_VL : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type1:$src, type2:$mask, type3:$vl);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_FPROUND_VL, riscv_fpround_vl>;

// Pseudo equivalent to a RISCVISD::TRUNCATE_VECTOR_VL
def G_TRUNC_VECTOR_VL : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type1:$src, type2:$mask, type3:$vl);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_TRUNC_VECTOR_VL, riscv_trunc_vector_vl>;

// Pseudo equivalent to a RISCVISD::VFNCVT_ROD_VL
def G_VFNCVT_ROD_VL : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type1:$src, type2:$mask, type3:$vl);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_VFNCVT_ROD_VL, riscv_fncvt_rod_vl>;

// Pseudo equivalent to RISCVISD::CLSW
def G_CLSW : RISCVGenericInstruction {
  let OutOperandList = (outs type0:$dst);
  let InOperandList = (ins type0:$src);
  let hasSideEffects = false;
}
def : GINodeEquiv<G_CLSW , riscv_clsw>;

// Pseudo equivalent to a software guarded indirect branch,
// RISCVISD::SW_GUARDED_BRIND.
def G_SW_GUARDED_BRIND : RISCVGenericInstruction {
  let OutOperandList = (outs);
  let InOperandList = (ins ptype0:$target);
  let hasSideEffects = false;
  let isBranch = true;
  let isTerminator = true;
  let isBarrier = true;
  let isIndirectBranch = true;
}
def : GINodeEquiv<G_SW_GUARDED_BRIND, riscv_sw_guarded_brind>;
