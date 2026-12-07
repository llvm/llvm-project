; RUN: llc < %s -mtriple=x86_64-unknown-linux-gnu -mattr=+avx512bw -O0 | FileCheck %s
; UNSUPPORTED: expensive_checks

; Shapes that scalarize into more than 65535 values (#214666, #7622). The type
; legalizer's expensive checks walk the whole DAG for every node, which takes
; minutes here.

define i8 @scalarized_arg_65537(<65537 x i8> %v) {
; CHECK-LABEL: scalarized_arg_65537:
; CHECK: retq
  %e = extractelement <65537 x i8> %v, i32 65536
  ret i8 %e
}

define void @merge_values_65536(ptr %p, ptr %q) {
; CHECK-LABEL: merge_values_65536:
; CHECK: retq
  %v = load [65536 x i8], ptr %p
  store [65536 x i8] %v, ptr %q
  ret void
}
