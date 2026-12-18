// RUN: llvm-tblgen -warn-on-skipped-patterns -gen-global-isel -I %p/../../../include %s -I %p/../Common -o /dev/null 2>&1 | FileCheck %s
// RUN: llvm-tblgen -warn-on-skipped-patterns -gen-global-isel -I %p/../../../include %s -I %p/../Common -o /dev/null -DIGNORE 2>&1 | FileCheck --allow-empty --check-prefix=IGNORED %s

include "llvm/Target/Target.td"
include "GlobalISelEmitterCommon.td"

//===- Boiler plate target code -===//

def complex : Operand<i32>, ComplexPattern<i32, 2, "SelectComplexPattern", []> {
  let MIOperandInfo = (ops i32imm, i32imm);
}

def gi_complex :
    GIComplexOperandMatcher<s32, "selectComplexPattern">,
    GIComplexPatternEquiv<complex>;
def complex_rr : Operand<i32>, ComplexPattern<i32, 2, "SelectComplexPatternRR", []> {
  let MIOperandInfo = (ops GPR32, GPR32);
}

def gi_complex_rr :
    GIComplexOperandMatcher<s32, "selectComplexPatternRR">,
    GIComplexPatternEquiv<complex_rr>;

def INSN : I<(outs GPR32:$dst), (ins GPR32:$src1, complex:$src2), []>;
def FCVT : I<(outs GPR32:$dst), (ins FPR32:$src), []>;

//===- Bail out when we define a variable twice wrt complex suboperands. -===//

#ifdef IGNORE
let GISelShouldIgnore = 1 in
#endif
// IGNORED-NOT: warning: Skipped pattern: Error: {{.*}}
// CHECK: warning: Skipped pattern: Error: Complex suboperand x referenced by different operands: complex_rr:x:y and complex_rr:x:z.
def : Pat<(add (complex_rr GPR32:$x, GPR32:$y),
               (complex_rr GPR32:$x, GPR32:$z)),
               (INSN GPR32:$z, complex:$y)>;

//===- Bail out when fp_to_[su]int_sat saturation width != result width. -===//

// CHECK: warning: Skipped pattern: Saturation width must match the result width
def : Pat<(i32 (fp_to_sint_sat (f32 FPR32:$src), i8)),
          (FCVT FPR32:$src)>;

//===- Bail out when an SDNodeXForm is applied to a ComplexPattern operand. -===//

def complex_imm : ComplexPattern<i32, 1, "SelectComplexPatternImm", []>;
def gi_complex_imm :
    GIComplexOperandMatcher<s32, "selectComplexPatternImm">,
    GIComplexPatternEquiv<complex_imm>;

def negimm : SDNodeXForm<imm, [{
  return CurDAG->getTargetConstant(-N->getSExtValue(), SDLoc(N), MVT::i32);
}]>;
def gi_negimm : GICustomOperandRenderer<"renderNegImm">,
  GISDNodeXFormEquiv<negimm>;

def ADDI : I<(outs GPR32:$dst), (ins GPR32:$src1, i32imm:$src2), []>;

// CHECK: warning: Skipped pattern: SDNodeXForm negimm of a ComplexPattern operand is not supported
def : Pat<(sub GPR32:$src1, (complex_imm i32:$src2)),
          (ADDI GPR32:$src1, (negimm $src2))>;
