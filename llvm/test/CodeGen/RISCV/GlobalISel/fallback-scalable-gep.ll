; RUN: llc -irparser-canonicalize-geps=false -mtriple=riscv64 -mattr=+v -O0 -global-isel -global-isel-abort=2 %s -o - 2>&1 | FileCheck %s

; Scalable GEP strides are non-canonical. IRTranslator fails translation and
; GISel falls back to SelectionDAG.

; CHECK: warning: Instruction selection used fallback path for gep_scalable
; CHECK: warning: Instruction selection used fallback path for gep_scalable_var

; CHECK-LABEL: gep_scalable:
; CHECK: csrr a1, vlenb
; CHECK: slli a1, a1, 2
; CHECK: add a0, a0, a1
define ptr @gep_scalable(ptr %p) {
  %q = getelementptr <vscale x 16 x i8>, ptr %p, i64 2
  ret ptr %q
}

; CHECK-LABEL: gep_scalable_var:
; CHECK: csrr a1, vlenb
; CHECK: call __muldi3
define ptr @gep_scalable_var(ptr %p, i64 %idx) {
  %q = getelementptr <vscale x 16 x i8>, ptr %p, i64 %idx
  ret ptr %q
}
