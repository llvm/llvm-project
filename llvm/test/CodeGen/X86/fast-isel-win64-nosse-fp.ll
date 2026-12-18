; RUN: not --crash llc < %s -O0 -mtriple=x86_64-pc-windows-msvc -mattr=-sse 2>&1 | FileCheck %s

; Win64 without SSE returns f32/f64 bitconverted in eax/rax; FastISel fails
; with "SSE register return with SSE disabled" instead of using DAG ISel.

; CHECK: LLVM ERROR: SSE register return with SSE disabled

declare float @getf()
declare double @getd()
declare void @usef(float)
declare void @used(double)

define void @f32_in_eax() {
  %r = call float @getf()
  call void @usef(float %r)
  ret void
}

define void @f64_in_rax() {
  %r = call double @getd()
  call void @used(double %r)
  ret void
}
