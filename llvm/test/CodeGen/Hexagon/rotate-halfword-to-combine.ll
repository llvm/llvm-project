; RUN: llc -mtriple=hexagon -mcpu=hexagonv85 < %s | FileCheck %s

; A rotate of an i32 by 16 is a halfword swap and can be selected as
; A2_combine_lh(X, X) (an ALU32_3op instruction that can issue on any of the
; four slots) instead of S6_rol_i_r (an S_2op instruction restricted to
; slots 2 and 3).  In loops where the rotate would compete with a multiply
; (also XTYPE, slots 2/3) or a shift for issue slots, the switch to combine
; frees an XTYPE slot per iteration.
;
; This test covers the four IR spellings that reach ISel as an
; ISD::ROTL / ISD::ROTR by 16, plus negative cases (non-halfword-boundary
; rotates on i32, and any rotate on i64) that must still emit `rol`.

; --- rotl(X, 16) via llvm.fshl.i32(x, x, 16) --------------------------------
; CHECK-LABEL: rol32_16:
; CHECK: r{{[0-9]+}} = combine(r{{[0-9]+}}.l,r{{[0-9]+}}.h)
; CHECK-NOT: rol(
define i32 @rol32_16(i32 %x) {
  %r = call i32 @llvm.fshl.i32(i32 %x, i32 %x, i32 16)
  ret i32 %r
}

; --- rotr(X, 16) via llvm.fshr.i32(x, x, 16) --------------------------------
; CHECK-LABEL: ror32_16:
; CHECK: r{{[0-9]+}} = combine(r{{[0-9]+}}.l,r{{[0-9]+}}.h)
; CHECK-NOT: rol(
define i32 @ror32_16(i32 %x) {
  %r = call i32 @llvm.fshr.i32(i32 %x, i32 %x, i32 16)
  ret i32 %r
}

; --- canonical swap idiom: (X << 16) | (X >> 16) ---------------------------
; DAGCombine folds this to ISD::ROTL(X, 16), which then matches our pattern.
; CHECK-LABEL: swap_shl_lshr:
; CHECK: r{{[0-9]+}} = combine(r{{[0-9]+}}.l,r{{[0-9]+}}.h)
; CHECK-NOT: rol(
define i32 @swap_shl_lshr(i32 %x) {
  %hi = shl i32 %x, 16
  %lo = lshr i32 %x, 16
  %r = or i32 %hi, %lo
  ret i32 %r
}

; --- masked-shl swap idiom: ((X & 0xffff) << 16) | (X >> 16) ---------------
; stripConstantMask peels the AND, DAGCombine forms ROTL, our pattern fires.
; CHECK-LABEL: swap_maskshl_lshr:
; CHECK: r{{[0-9]+}} = combine(r{{[0-9]+}}.l,r{{[0-9]+}}.h)
; CHECK-NOT: rol(
define i32 @swap_maskshl_lshr(i32 %x) {
  %lo_val = and i32 %x, 65535
  %hi = shl i32 %lo_val, 16
  %lo = lshr i32 %x, 16
  %r = or i32 %hi, %lo
  ret i32 %r
}

; --- reversed-operand swap idiom: (X >> 16) | (X << 16) -------------------
; Operand order into the `or` must not matter; DAGCombine still forms ROTL.
; CHECK-LABEL: swap_or_reversed:
; CHECK: r{{[0-9]+}} = combine(r{{[0-9]+}}.l,r{{[0-9]+}}.h)
; CHECK-NOT: rol(
define i32 @swap_or_reversed(i32 %x) {
  %lo = lshr i32 %x, 16
  %hi = shl i32 %x, 16
  %r = or i32 %lo, %hi
  ret i32 %r
}

; --- disjoint swap via add: (X << 16) + (X >> 16) --------------------------
; The two halves are disjoint, so `add` is equivalent to `or`; it likewise
; reaches ISel as ROTL and selects the combine.
; CHECK-LABEL: swap_add:
; CHECK: r{{[0-9]+}} = combine(r{{[0-9]+}}.l,r{{[0-9]+}}.h)
; CHECK-NOT: rol(
define i32 @swap_add(i32 %x) {
  %hi = shl i32 %x, 16
  %lo = lshr i32 %x, 16
  %r = add i32 %hi, %lo
  ret i32 %r
}

; --- negative: rotl by 8 (byte, not halfword) must stay as rol ------------
; A rotate that crosses a sub-halfword boundary needs real bit splicing;
; there is no single-instruction combine equivalent.
; CHECK-LABEL: rol32_8:
; CHECK: rol(r{{[0-9]+}},#8)
; CHECK-NOT: combine(r{{[0-9]+}}.l,r{{[0-9]+}}.h)
define i32 @rol32_8(i32 %x) {
  %r = call i32 @llvm.fshl.i32(i32 %x, i32 %x, i32 8)
  ret i32 %r
}

; --- negative: i64 rotate by 32 must stay as rol --------------------------
; Swapping the two 32-bit halves of an i64 register pair is NOT free -- a
; REG_SEQUENCE cannot rename subregs in place, and A2_combinew produces two
; packets in the same-source/same-destination case where S6_rol_i_p reuses
; the register in place with one packet.
; CHECK-LABEL: rol64_32:
; CHECK: rol(r{{[0-9]+}}:{{[0-9]+}},#32)
define i64 @rol64_32(i64 %x) {
  %r = call i64 @llvm.fshl.i64(i64 %x, i64 %x, i64 32)
  ret i64 %r
}

; --- negative: i64 rotate by 16 must stay as rol --------------------------
; A 16-bit i64 rotate is byte-aligned, so it *could* be a single S2_valignib,
; but that is an S-class op (slots 2/3) just like S6_rol_i_p -- no issue slot
; is gained, unlike the i32 combine (ALU32, any of 4 slots).  So it stays rol.
; CHECK-LABEL: rol64_16:
; CHECK: rol(r{{[0-9]+}}:{{[0-9]+}},#16)
define i64 @rol64_16(i64 %x) {
  %r = call i64 @llvm.fshl.i64(i64 %x, i64 %x, i64 16)
  ret i64 %r
}

declare i32 @llvm.fshl.i32(i32, i32, i32)
declare i32 @llvm.fshr.i32(i32, i32, i32)
declare i64 @llvm.fshl.i64(i64, i64, i64)
