; RUN: not llc -global-isel=0 -mtriple=amdgpu6.00-mesa-mesa3d -filetype=null %s 2>&1 | FileCheck %s
; RUN: not llc -global-isel=1 -global-isel-abort=0 -mtriple=amdgpu6.00-mesa-mesa3d -filetype=null %s 2>&1 | FileCheck %s
; RUN: not llc -global-isel=0 -mtriple=amdgpu9.00-mesa-mesa3d -filetype=null %s 2>&1 | FileCheck %s
; RUN: not llc -global-isel=1 -global-isel-abort=0 -mtriple=amdgpu9.00-mesa-mesa3d -filetype=null %s 2>&1 | FileCheck %s

; AMDGPU has no f64 sin, cos or pow instruction and no libm to call, so these
; must be reported as unsupported rather than selected. f64 FSIN/FCOS/FPOW used
; to default to Legal and reach instruction selection, crashing with "Cannot
; select"; under GlobalISel sin and cos were lowered to a non-existent f64
; v_sin/v_cos and crashed later still. GlobalISel now fails to legalize and
; falls back to SelectionDAG, which emits the diagnostics below -- so the two
; selectors produce the same output and neither crashes.

; The diagnostics carry no function name, and FileCheck matches them in order,
; so each function is annotated with exactly what it contributes.

; CHECK: error: no libcall available for fsin
define double @test_sin_f64(double %x) {
  %r = call double @llvm.sin.f64(double %x)
  ret double %r
}

; CHECK: error: no libcall available for fcos
define double @test_cos_f64(double %x) {
  %r = call double @llvm.cos.f64(double %x)
  ret double %r
}

; CHECK: error: no libcall available for fpow
define double @test_pow_f64(double %x, double %y) {
  %r = call double @llvm.pow.f64(double %x, double %y)
  ret double %r
}

; sincos lowers to cos and sin, in that order, so it inherits the restriction
; from both.
; CHECK: error: no libcall available for fcos
; CHECK: error: no libcall available for fsin
define { double, double } @test_sincos_f64(double %x) {
  %r = call { double, double } @llvm.sincos.f64(double %x)
  ret { double, double } %r
}

; Vectors scalarize first, so a <2 x double> reports once per element.
; CHECK-COUNT-2: error: no libcall available for fsin
define <2 x double> @test_sin_v2f64(<2 x double> %x) {
  %r = call <2 x double> @llvm.sin.v2f64(<2 x double> %x)
  ret <2 x double> %r
}

; CHECK-COUNT-2: error: no libcall available for fcos
define <2 x double> @test_cos_v2f64(<2 x double> %x) {
  %r = call <2 x double> @llvm.cos.v2f64(<2 x double> %x)
  ret <2 x double> %r
}

; CHECK: error: no libcall available for fcos
; CHECK: error: no libcall available for fsin
; CHECK: error: no libcall available for fcos
; CHECK: error: no libcall available for fsin
define { <2 x double>, <2 x double> } @test_sincos_v2f64(<2 x double> %x) {
  %r = call { <2 x double>, <2 x double> } @llvm.sincos.v2f64(<2 x double> %x)
  ret { <2 x double>, <2 x double> } %r
}
