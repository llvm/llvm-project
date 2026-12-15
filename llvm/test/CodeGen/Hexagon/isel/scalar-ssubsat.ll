; Auto-selection of A2_subsat (saturating signed subtract) for i32 ssubsat.
; There is no 64-bit saturating subtract, so i64 must keep expanding.
;
; RUN: llc -mtriple=hexagon -mcpu=hexagonv79 -O2 < %s | FileCheck %s

; Operand order matters: the result must be r0-r1, not r1-r0.
; CHECK-LABEL: ssubsat_i32:
; CHECK-NOT: cmp
; CHECK: r0 = sub(r0,r1):sat
define i32 @ssubsat_i32(i32 %a, i32 %b) {
  %r = call i32 @llvm.ssub.sat.i32(i32 %a, i32 %b)
  ret i32 %r
}

; There is no 64-bit saturating subtract, so this must keep expanding to the
; generic compare/select sequence rather than selecting a non-existent
; instruction.
; CHECK-LABEL: ssubsat_i64:
; CHECK: sub(r1:0,r3:2)
; CHECK: mux(
define i64 @ssubsat_i64(i64 %a, i64 %b) {
  %r = call i64 @llvm.ssub.sat.i64(i64 %a, i64 %b)
  ret i64 %r
}

; Saturating add still selects its own instruction (no regression).
; CHECK-LABEL: saddsat_i32:
; CHECK: r0 = add(r0,r1):sat
define i32 @saddsat_i32(i32 %a, i32 %b) {
  %r = call i32 @llvm.sadd.sat.i32(i32 %a, i32 %b)
  ret i32 %r
}

declare i32 @llvm.ssub.sat.i32(i32, i32)
declare i64 @llvm.ssub.sat.i64(i64, i64)
declare i32 @llvm.sadd.sat.i32(i32, i32)
