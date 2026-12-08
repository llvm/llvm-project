; RUN: not llc -mtriple=sparc -mattr=+soft-float < %s 2>&1 | FileCheck %s
; RUN: not llc -mtriple=sparcv9 -mattr=+soft-float < %s 2>&1 | FileCheck %s

;; With soft-float there are no floating-point registers, as in GCC.

; CHECK: error: could not allocate output register for constraint 'f'
define float @f_float(float %a) {
  %r = call float asm "fmovs $1, $0", "=f,f"(float %a)
  ret float %r
}

; CHECK: error: could not allocate output register for constraint 'e'
define double @e_double(double %a) {
  %r = call double asm "fmovd $1, $0", "=e,e"(double %a)
  ret double %r
}

; CHECK: error: could not allocate input reg for constraint 'f'
define void @f_input(float %a) {
  call void asm sideeffect "st $0, [%sp]", "f"(float %a)
  ret void
}

; CHECK: error: could not allocate input reg for constraint 'e'
define void @e_input_fp128(fp128 %a) {
  call void asm sideeffect "std $0, [%sp]", "e"(fp128 %a)
  ret void
}
