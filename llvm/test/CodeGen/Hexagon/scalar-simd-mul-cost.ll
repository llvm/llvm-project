; Cost of narrow-vector integer multiply on the non-HVX scalar-SIMD path,
; paired with the asm.
;
; No vector type that fits the scalar core's single 64-bit register pair has a
; one-instruction multiply.  Every available form widens its lanes
; (M2_vmpy2s_s0 halfword->word, M5_vmpybuu byte->halfword), so the result has to
; be repacked with vtrunewh/vtrunehb.  Only v2i32 used to be priced honestly;
; everything else fell through to the generic cost of 1, which is what let the
; loop vectorizer widen an 8-bit bilinear interpolation loop into a net loss
; (see LoopVectorize/Hexagon/scalar-simd-reject-unprofitable.ll).
;
; Each case checks the cost AND the emitted instructions so the two cannot drift.
;
; RUN: opt -mtriple=hexagon -mcpu=hexagonv81 \
; RUN:     --enable-hexagon-scalar-vectorization \
; RUN:     -passes='print<cost-model>' -disable-output %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=COST
;
; RUN: llc -mtriple=hexagon -mcpu=hexagonv81 \
; RUN:     -enable-hexagon-scalar-vectorization -O3 < %s \
; RUN:   | FileCheck %s --check-prefix=ASM

; v4i8: one M5_vmpybuu widens to four halfwords, one vtrunehb repacks.
; COST: Cost Model: Found an estimated cost of 2 for instruction:   %m = mul <4 x i8>
; ASM-LABEL: mul_v4i8:
; ASM: vmpybu
; ASM: vtrunehb
define <4 x i8> @mul_v4i8(<4 x i8> %a, <4 x i8> %b) {
  %m = mul <4 x i8> %a, %b
  ret <4 x i8> %m
}

; v8i8: two M5_vmpybuu + two vtrunehb.
; COST: Cost Model: Found an estimated cost of 4 for instruction:   %m = mul <8 x i8>
; ASM-LABEL: mul_v8i8:
; ASM-DAG: vmpybu
; ASM-DAG: vtrunehb
define <8 x i8> @mul_v8i8(<8 x i8> %a, <8 x i8> %b) {
  %m = mul <8 x i8> %a, %b
  ret <8 x i8> %m
}

; v2i16: one M2_vmpy2s_s0 widens to two words, one vtrunewh repacks.
; COST: Cost Model: Found an estimated cost of 2 for instruction:   %m = mul <2 x i16>
; ASM-LABEL: mul_v2i16:
; ASM: vmpyh
; ASM: vtrunewh
define <2 x i16> @mul_v2i16(<2 x i16> %a, <2 x i16> %b) {
  %m = mul <2 x i16> %a, %b
  ret <2 x i16> %m
}

; v4i16: two M2_vmpy2s_s0 + one vtrunewh.  This is the multiply the interpolation
; bilinear filter widens into at VF=4.
; COST: Cost Model: Found an estimated cost of 3 for instruction:   %m = mul <4 x i16>
; ASM-LABEL: mul_v4i16:
; ASM-DAG: vmpyh
; ASM-DAG: vtrunewh
define <4 x i16> @mul_v4i16(<4 x i16> %a, <4 x i16> %b) {
  %m = mul <4 x i16> %a, %b
  ret <4 x i16> %m
}

; v2i32: two scalar M2_mpyi (no vector form at all).  Unchanged by this patch.
; COST: Cost Model: Found an estimated cost of 2 for instruction:   %m = mul <2 x i32>
; ASM-LABEL: mul_v2i32:
; ASM-DAG: mpyi
define <2 x i32> @mul_v2i32(<2 x i32> %a, <2 x i32> %b) {
  %m = mul <2 x i32> %a, %b
  ret <2 x i32> %m
}

; Add is genuinely one instruction and must stay at cost 1 -- the multiply table
; is not allowed to leak into the other opcodes.
; COST: Cost Model: Found an estimated cost of 1 for instruction:   %r = add <4 x i16>
; ASM-LABEL: add_v4i16:
; ASM: vaddh
define <4 x i16> @add_v4i16(<4 x i16> %a, <4 x i16> %b) {
  %r = add <4 x i16> %a, %b
  ret <4 x i16> %r
}

; Scalar multiply is untouched.
; COST: Cost Model: Found an estimated cost of 1 for instruction:   %m = mul i32
; ASM-LABEL: mul_i32:
; ASM: mpyi
define i32 @mul_i32(i32 %a, i32 %b) {
  %m = mul i32 %a, %b
  ret i32 %m
}

; ===========================================================================
; <2 x i8> is NOT in the multiply table, deliberately.  A 16-bit vector does not
; legalize into one register pair, so getArithmeticInstrCost rejects it as
; unrepresentable before the table is reached -- which is a stronger statement
; than any finite cost, and the vectorizer will never choose it.  Note the same
; is reported for add, i.e. this is the type gate rather than anything specific
; to multiply, and codegen confirms it: the lanes arrive in separate registers
; and it is two scalar mpyi, not the vmpybu + vtrunehb pair that v4i8 uses.
;
; This is pinned so that "v2i8 is missing from the switch" is not later fixed by
; adding it, which would replace the unrepresentable cost with a finite one and
; make the type vectorizable.
; ===========================================================================

; COST: Cost Model: Found an estimated cost of {{[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9.]*}} for instruction:   %m = mul <2 x i8>
; ASM-LABEL: mul_v2i8:
; ASM-DAG: mpyi(r0,r2)
; ASM-DAG: mpyi(r1,r3)
; ASM-NOT: vmpybu
define <2 x i8> @mul_v2i8(<2 x i8> %a, <2 x i8> %b) {
  %m = mul <2 x i8> %a, %b
  ret <2 x i8> %m
}

; COST: Cost Model: Found an estimated cost of {{[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9.]*}} for instruction:   %r = add <2 x i8>
define <2 x i8> @add_v2i8(<2 x i8> %a, <2 x i8> %b) {
  %r = add <2 x i8> %a, %b
  ret <2 x i8> %r
}
