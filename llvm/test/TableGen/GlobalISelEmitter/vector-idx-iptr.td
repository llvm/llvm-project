// RUN: not llvm-tblgen -gen-dag-isel -DCAST -I %p/../../../include -I %p/../Common %s 2>&1 | FileCheck %s
// RUN: not llvm-tblgen -gen-dag-isel -DIMMLEAF -I %p/../../../include -I %p/../Common %s 2>&1 | FileCheck %s
// RUN: not llvm-tblgen -gen-dag-isel -DCOMPLEX -I %p/../../../include -I %p/../Common %s 2>&1 | FileCheck %s
// RUN: not llvm-tblgen -gen-dag-isel -DOPERAND -I %p/../../../include -I %p/../Common %s 2>&1 | FileCheck %s

// iVecIdx and iPTR are distinct types: a vector index can't be typed as iPTR.

// CHECK: error: Type set is empty for each HW mode in '{{.+}}'

include "llvm/Target/Target.td"
include "GlobalISelEmitterCommon.td"

def INSERT_ZERO : I<(outs VecReg128:$dst), (ins VecReg128:$src, GPR32:$elt), []>;
def INSERT_IDX : I<(outs VecReg128:$dst),
                   (ins VecReg128:$src, GPR32:$elt, GPR32:$idx), []>;

#ifdef CAST
def : Pat<(vector_insert VecReg128:$src, GPR32:$elt, (iPTR 0)),
          (INSERT_ZERO $src, $elt)>;
#endif

#ifdef IMMLEAF
def immPtr : ImmLeaf<iPTR, [{ return Imm < 4; }]>;
def : Pat<(vector_insert VecReg128:$src, GPR32:$elt, immPtr:$i),
          (INSERT_ZERO $src, $elt)>;
#endif

#ifdef COMPLEX
def PtrIdx : ComplexPattern<iPTR, 1, "SelectIdx">;
def : Pat<(vector_insert VecReg128:$src, GPR32:$elt, (PtrIdx GPR32:$idx)),
          (INSERT_IDX $src, $elt, $idx)>;
#endif

#ifdef OPERAND
def ptrimm : Operand<iPTR>;
def INSERT_IMM : I<(outs VecReg128:$dst),
                   (ins VecReg128:$src, GPR32:$elt, ptrimm:$n),
                   [(set VecReg128:$dst,
                         (vector_insert VecReg128:$src, GPR32:$elt, imm:$n))]>;
#endif
