; RUN: llc < %s -mtriple=x86_64 -stop-after=finalize-isel -simplify-mir | FileCheck %s
; RUN: llc < %s -mtriple=x86_64-windows-msvc -stop-after=finalize-isel -simplify-mir | FileCheck %s

; Only Windows passes the fifth argument on the stack, but the body is the same.
define void @f(i64 %a, i64 %b, i64 %c, i64 %d, i64 %e) {
  ret void
}
