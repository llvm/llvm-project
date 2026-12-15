; RUN: llc -mtriple=hexagon < %s | FileCheck %s

; Test that repeated floating-point divisions by the same divisor are combined
; into a single division (reciprocal) and multiplications when the divisions
; allow reciprocals (arcp). fdiv is expanded in ISel, so use "sfrecipa" as a
; proxy for fdiv.

; Only one "fdiv" should be present for reciprocal.
define void @test_fast(float %a, float %b, float %c, float %d, ptr %out) {
; CHECK-LABEL: test_fast:
; CHECK: = sfrecipa
; CHECK-NOT: = sfrecipa
  %div1 = fdiv fast float %a, %d
  %div2 = fdiv fast float %b, %d
  %div3 = fdiv fast float %c, %d
  store float %div1, ptr %out
  %out1 = getelementptr float, ptr %out, i32 1
  store float %div2, ptr %out1
  %out2 = getelementptr float, ptr %out, i32 2
  store float %div3, ptr %out2
  ret void
}

; The threshold is two divisions, and arcp alone is enough.
define void @test_arcp_two(float %a, float %b, float %d, ptr %out) {
; CHECK-LABEL: test_arcp_two:
; CHECK: = sfrecipa
; CHECK-NOT: = sfrecipa
  %div1 = fdiv arcp float %a, %d
  %div2 = fdiv arcp float %b, %d
  store float %div1, ptr %out
  %out1 = getelementptr float, ptr %out, i32 1
  store float %div2, ptr %out1
  ret void
}

; Without arcp, all three divisions must be kept.
define void @test_no_fast(float %a, float %b, float %c, float %d, ptr %out) {
; CHECK-LABEL: test_no_fast:
; CHECK: = sfrecipa
; CHECK: = sfrecipa
; CHECK: = sfrecipa
  %div1 = fdiv float %a, %d
  %div2 = fdiv float %b, %d
  %div3 = fdiv float %c, %d
  store float %div1, ptr %out
  %out1 = getelementptr float, ptr %out, i32 1
  store float %div2, ptr %out1
  %out2 = getelementptr float, ptr %out, i32 2
  store float %div3, ptr %out2
  ret void
}
