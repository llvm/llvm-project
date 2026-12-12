; REQUIRES: asserts
; RUN: llc -mtriple=x86_64 -debug-only=dagcombine -filetype=null < %s 2>&1 | FileCheck %s

; PR149798 - %shared is used on both paths below the final freeze. Once the
; combiner has pushed a freeze through %shared, it should recognize the same
; defined value when it reaches the other path.
; CHECK: Combining: {{t[0-9]+}}: f32 = freeze [[ROOT:t[0-9]+]]
; CHECK: into: [[ROOT]]: f32 = fmul {{t[0-9]+}}, [[RIGHT:t[0-9]+]]
; CHECK: Combining: [[RIGHT]]: f32 = freeze [[SHARED:t[0-9]+]]
; CHECK-NOT: Combining: {{t[0-9]+}}: f32 = freeze [[SHARED]]{{$}}
define float @shared_fmul(float %x) {
  %a = fmul float %x, %x
  %b = fmul float %a, %x
  %c = fmul float %b, %x
  %d = fmul float %c, %b
  %e = fmul float %d, %x
  %shared = fmul float %e, %d
  %left = fmul float %shared, %x
  %root = fmul float %left, %shared
  %result = freeze float %root
  ret float %result
}
