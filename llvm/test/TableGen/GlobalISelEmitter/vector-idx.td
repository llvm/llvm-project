// RUN: llvm-tblgen -gen-global-isel -optimize-match-table=false -I %p/../../../include -I %p/../Common %s | FileCheck %s --check-prefix=GISEL
// RUN: llvm-tblgen -gen-dag-isel -I %p/../../../include -I %p/../Common %s | FileCheck %s --check-prefix=SDAG

// The index of vector_insert has the iVecIdx type (SDTCisVecIdxTy), whose width
// is only known at selection time (TargetLowering::getVectorIdxWidth). Check
// that GlobalISel imports such patterns with a GIM_CheckIsVectorIdxType check,
// that an index can be spelled as iVecIdx, and that an explicit concrete index
// type takes precedence.

include "llvm/Target/Target.td"
include "GlobalISelEmitterCommon.td"

def u8imm : Operand<i8>;

def INSERT_IMM : I<(outs VecReg128:$dst),
                   (ins VecReg128:$src, GPR32:$elt, u8imm:$idx), []>;
def INSERT_ZERO : I<(outs VecReg128:$dst), (ins VecReg128:$src, GPR32:$elt), []>;
def INSERT_REG : I<(outs VecReg128:$dst),
                   (ins VecReg128:$src, GPR32:$elt, GPR32:$idx), []>;

// An explicitly typed iVecIdx index.
// GISEL:      GIM_CheckOpcode, /*MI*/0, GIMT_Encode2(TargetOpcode::G_INSERT_VECTOR_ELT),
// GISEL:      // MIs[0] Operand 3
// GISEL-NEXT: GIM_CheckIsVectorIdxType, /*MI*/0, /*Op*/3,
// GISEL-NEXT: GIM_CheckConstantInt8, /*MI*/0, /*Op*/3, 0,
// GISEL-NEXT: // (vector_insert:{ *:[v4i32] } VecReg128:{ *:[v4i32] }:$src, GPR32:{ *:[i32] }:$elt, 0:{ *:[iVecIdx] })  =>  (INSERT_ZERO:{ *:[v4i32] } ?:{ *:[v4i32] }:$src, ?:{ *:[i32] }:$elt)
def : Pat<(vector_insert VecReg128:$src, GPR32:$elt, (iVecIdx 0)),
          (INSERT_ZERO $src, $elt)>;

// The immediate index is checked both on G_INSERT_VECTOR_ELT and on the
// G_CONSTANT that defines it. The instruction operand stays i8.
// GISEL:      GIM_CheckOpcode, /*MI*/0, GIMT_Encode2(TargetOpcode::G_INSERT_VECTOR_ELT),
// GISEL:      // MIs[0] idx
// GISEL-NEXT: GIM_CheckIsVectorIdxType, /*MI*/0, /*Op*/3,
// GISEL-NEXT: GIM_RecordInsn, /*DefineMI*/1, /*MI*/0, /*OpIdx*/3, // MIs[1]
// GISEL-NEXT: GIM_CheckNumOperands, /*MI*/1, /*Expected*/2,
// GISEL-NEXT: GIM_CheckOpcode, /*MI*/1, GIMT_Encode2(TargetOpcode::G_CONSTANT),
// GISEL-NEXT: // MIs[1] Operand 0
// GISEL-NEXT: GIM_CheckIsVectorIdxType, /*MI*/1, /*Op*/0,
// GISEL:      // (vector_insert:{ *:[v4i32] } VecReg128:{ *:[v4i32] }:$src, GPR32:{ *:[i32] }:$elt, (imm:{ *:[iVecIdx] }):$idx)  =>  (INSERT_IMM:{ *:[v4i32] } ?:{ *:[v4i32] }:$src, ?:{ *:[i32] }:$elt, (imm:{ *:[i8] }):$idx)
// GISEL-NEXT: GIR_BuildRootMI, /*Opcode*/GIMT_Encode2(MyTarget::INSERT_IMM),
// GISEL:      GIR_CopyConstantAsSImm, /*NewInsnID*/0, /*OldInsnID*/1, // idx
def : Pat<(vector_insert VecReg128:$src, GPR32:$elt, imm:$idx),
          (INSERT_IMM $src, $elt, imm:$idx)>;

// An explicit concrete index type takes precedence over iVecIdx.
// GISEL:      GIM_CheckOpcode, /*MI*/0, GIMT_Encode2(TargetOpcode::G_INSERT_VECTOR_ELT),
// GISEL:      // MIs[0] idx
// GISEL-NEXT: GIM_RootCheckType, /*Op*/3, /*Type*/GILLT_s32,
// GISEL:      // (vector_insert:{ *:[v4i32] } VecReg128:{ *:[v4i32] }:$src, GPR32:{ *:[i32] }:$elt, GPR32:{ *:[i32] }:$idx)  =>  (INSERT_REG:{ *:[v4i32] } ?:{ *:[v4i32] }:$src, ?:{ *:[i32] }:$elt, ?:{ *:[i32] }:$idx)
def : Pat<(vector_insert VecReg128:$src, GPR32:$elt, (i32 GPR32:$idx)),
          (INSERT_REG $src, $elt, $idx)>;

// SelectionDAG doesn't check the iVecIdx index type: it is implied by the node.
// SDAG:      OPC_CheckChild2Integer, 0,
// SDAG-NEXT: OPC_CheckType, MVT::v4i32,
// SDAG-NEXT: OPC_MorphNodeTo1None, TARGET_VAL(MyTarget::INSERT_ZERO),
// SDAG:      OPC_RecordChild2, // #2 = $idx
// SDAG:      OPC_CheckOpcode, TARGET_VAL(ISD::Constant),
// SDAG-NEXT: OPC_MoveParent,
// SDAG-NEXT: OPC_CheckType, MVT::v4i32,
// SDAG-NEXT: OPC_EmitConvertToTarget2,
// SDAG-NEXT: OPC_MorphNodeTo1None, TARGET_VAL(MyTarget::INSERT_IMM),
// SDAG:      OPC_CheckChild2TypeI32,
// SDAG-NEXT: OPC_CheckType, MVT::v4i32,
// SDAG-NEXT: OPC_MorphNodeTo1None, TARGET_VAL(MyTarget::INSERT_REG),
