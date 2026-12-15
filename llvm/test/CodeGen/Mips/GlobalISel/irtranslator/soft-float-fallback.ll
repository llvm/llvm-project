; GlobalISel has no soft-float support, so soft-float functions fall back to
; SelectionDAG.

; RUN: llc -mtriple=mipsel-linux-gnu -mattr=+soft-float -global-isel \
; RUN:   -global-isel-abort=2 -pass-remarks-missed='gisel*' < %s 2>&1 \
; RUN:   | FileCheck %s
; RUN: not --crash llc -mtriple=mipsel-linux-gnu -mattr=+soft-float \
; RUN:   -global-isel < %s 2>&1 | FileCheck %s --check-prefix=ERROR

; CHECK: remark: <unknown>:0:0: unable to lower arguments: float (float) (in function: fabs_f32)
; CHECK: warning: Instruction selection used fallback path for fabs_f32
; CHECK: remark: <unknown>:0:0: unable to lower arguments: float (float, float) (in function: fadd_f32)
; CHECK: warning: Instruction selection used fallback path for fadd_f32
; CHECK: remark: <unknown>:0:0: unable to lower arguments: double () (in function: const_f64)
; CHECK: warning: Instruction selection used fallback path for const_f64

; ERROR: LLVM ERROR: unable to lower arguments: float (float) (in function: fabs_f32)

define float @fabs_f32(float %x) {
; CHECK-LABEL: fabs_f32:
; CHECK-NOT:     $f
; CHECK:         and $2, $4,
  %r = call float @llvm.fabs.f32(float %x)
  ret float %r
}

define float @fadd_f32(float %x, float %y) {
; CHECK-LABEL: fadd_f32:
; CHECK:         jal __addsf3
  %r = fadd float %x, %y
  ret float %r
}

define double @const_f64() {
; CHECK-LABEL: const_f64:
; CHECK-NOT:     $f
; CHECK:         jr $ra
  ret double 1.0
}
