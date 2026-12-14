; REQUIRES: asserts
; RUN: llc -mtriple=x86_64 -debug-only=dagcombine -filetype=null < %s 2>&1 | FileCheck %s

; PR149798 - Both operands of %root lead to %shared.
; FIXME: Pushing freeze through %left should not cause us to freeze
; %shared a second time.
; The frozen load is known to be defined even at the depth limit, but the
; chain is one operation too deep to prove that %shared is defined.
; CHECK: Combining: {{t[0-9]+}}: f32 = freeze [[ROOT:t[0-9]+]]
; CHECK: into: [[ROOT]]: f32 = fmul {{t[0-9]+}}, [[RIGHT:t[0-9]+]]
; CHECK: Combining: [[RIGHT]]: f32 = freeze [[SHARED:t[0-9]+]]
; CHECK: Combining: {{t[0-9]+}}: f32 = freeze [[SHARED]]{{$}}
define float @shared_fmul(ptr %p) {
  %input = load float, ptr %p
  %x = freeze float %input
  %a = fadd float %x, %x
  %b = fmul float %a, %x
  %c = fmul float %b, %x
  %d = fmul float %c, %x
  %e = fmul float %d, %x
  %f = fmul float %e, %x
  %shared = fmul float %f, %x
  %left = fmul float %shared, %x
  %root = fmul float %left, %shared
  %result = freeze float %root
  ret float %result
}
