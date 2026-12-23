; RUN: llc -O2 -mtriple=hexagon %s -o - | FileCheck %s

; This is a common pattern in scalar fft kernel, that uses
; std::complex of float types. Validate that we generate
; load double word instruction instead of two "load words". Load widening
; then folds the addasl into the address of the memd.
; CHECK-LABEL: test1
; CHECK-NOT: memw
; CHECK: memd(r{{[0-9]+}}+r{{[0-9]+}}<<#3)
; CHECK-NOT: memw

define float @test1(ptr %x, i32 %0) {
entry:
  %arrayidx = getelementptr { float, float }, ptr %x, i32 %0
  %arrayidx.real = load float, ptr %arrayidx, align 8
  %arrayidx.imagp = getelementptr i8, ptr %arrayidx, i32 4
  %arrayidx.imag = load float, ptr %arrayidx.imagp, align 4
  %add = fadd float %arrayidx.real, %arrayidx.imag
  ret float %add
}

; Validate that we do not generate load double word instruction if
; the alignment is not 8.
; CHECK-LABEL: test2
; CHECK: [[REG1:r[0-9]+]] = addasl(r{{[0-9]}},r{{[0-9]}},#3)
; CHECK-NOT:memd
; CHECK: memw({{.*}}<<#3)
; CHECK: memw([[REG1]]+#4)
define float @test2(ptr %x, i32 %0) {
entry:
  %arrayidx = getelementptr { float, float }, ptr %x, i32 %0
  %arrayidx.real = load float, ptr %arrayidx, align 4
  %arrayidx.imagp = getelementptr i8, ptr %arrayidx, i32 4
  %arrayidx.imag = load float, ptr %arrayidx.imagp, align 4
  %add = fadd float %arrayidx.real, %arrayidx.imag
  ret float %add
}

; Validate that Reg+Reg<<#imm is preferred pattern if there is
; no profitability in generating load double word instruction.
; CHECK-LABEL: test3
; CHECK-NOT: addasl(r{{[0-9]}},r{{[0-9]}},#3)
; CHECK: memw({{.*}}<<#3)
define float @test3(ptr %x, i32 %0) {
entry:
  %arrayidx = getelementptr { float, float }, ptr %x, i32 %0
  %arrayidx.real = load float, ptr %arrayidx, align 4
  %add = fadd float %arrayidx.real, 10.0
  ret float %add
}

