; Cost of vector shifts on the non-HVX scalar-SIMD path, paired with the asm.
;
; Hexagon's vaslh/vasrh/vlsrh/vaslw/vasrw/vlsrw take ONE shift amount for the
; whole vector, so:
;   * a splat amount on halfword-or-wider lanes is a single instruction;
;   * a splat amount on BYTE lanes has no instruction at all -- the lanes must be
;     widened to halfwords, shifted, and narrowed back;
;   * a per-lane (non-splat) amount has no vector form and is scalarized into
;     extract / shift / insert per lane.  The generic cost never saw this because
;     the vector type itself is legal, so it reported 2 for a 40-instruction
;     sequence.
;
; RUN: opt -mtriple=hexagon -mcpu=hexagonv81 \
; RUN:     --enable-hexagon-scalar-vectorization \
; RUN:     -passes='print<cost-model>' -disable-output %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=COST
;
; RUN: llc -mtriple=hexagon -mcpu=hexagonv81 \
; RUN:     -enable-hexagon-scalar-vectorization -O3 < %s \
; RUN:   | FileCheck %s --check-prefix=ASM

; ===========================================================================
; Splat amount, halfword-or-wider lanes: one instruction.
; ===========================================================================

; COST: Cost Model: Found an estimated cost of 1 for instruction:   %r = shl <2 x i16>
; ASM-LABEL: shl_v2i16_uni:
; ASM: vaslh(r1:0,#3)
define <2 x i16> @shl_v2i16_uni(<2 x i16> %a) {
  %r = shl <2 x i16> %a, <i16 3, i16 3>
  ret <2 x i16> %r
}

; COST: Cost Model: Found an estimated cost of 1 for instruction:   %r = ashr <4 x i16>
; ASM-LABEL: ashr_v4i16_uni:
; ASM: vasrh(r1:0,#5)
define <4 x i16> @ashr_v4i16_uni(<4 x i16> %a) {
  %r = ashr <4 x i16> %a, <i16 5, i16 5, i16 5, i16 5>
  ret <4 x i16> %r
}

; COST: Cost Model: Found an estimated cost of 1 for instruction:   %r = shl <2 x i32>
; ASM-LABEL: shl_v2i32_uni:
; ASM: vaslw(r1:0,#7)
define <2 x i32> @shl_v2i32_uni(<2 x i32> %a) {
  %r = shl <2 x i32> %a, <i32 7, i32 7>
  ret <2 x i32> %r
}

; A splat held in a register is still one instruction (register-amount form).
; COST: Cost Model: Found an estimated cost of 1 for instruction:   %r = shl <4 x i16>
; ASM-LABEL: shl_v4i16_splatreg:
; ASM: vaslh(r1:0,r2)
define <4 x i16> @shl_v4i16_splatreg(<4 x i16> %a, i16 %s) {
  %e = insertelement <4 x i16> poison, i16 %s, i32 0
  %v = shufflevector <4 x i16> %e, <4 x i16> poison, <4 x i32> zeroinitializer
  %r = shl <4 x i16> %a, %v
  ret <4 x i16> %r
}

; ===========================================================================
; Splat amount, BYTE lanes: no byte-lane vector shift exists.  Each 32-bit half
; is widened to halfwords, shifted, and narrowed back -- 3 instructions per half.
; ===========================================================================

; COST: Cost Model: Found an estimated cost of 3 for instruction:   %r = shl <4 x i8>
; ASM-LABEL: shl_v4i8_uni:
; ASM-DAG: vzxtbh
; ASM-DAG: vaslh
; ASM-DAG: vtrunehb
define <4 x i8> @shl_v4i8_uni(<4 x i8> %a) {
  %r = shl <4 x i8> %a, <i8 3, i8 3, i8 3, i8 3>
  ret <4 x i8> %r
}

; COST: Cost Model: Found an estimated cost of 6 for instruction:   %r = ashr <8 x i8>
; ASM-LABEL: ashr_v8i8_uni:
; ASM-DAG: vsxtbh
; ASM-DAG: vasrh
; ASM-DAG: vtrunehb
define <8 x i8> @ashr_v8i8_uni(<8 x i8> %a) {
  %r = ashr <8 x i8> %a, <i8 3, i8 3, i8 3, i8 3, i8 3, i8 3, i8 3, i8 3>
  ret <8 x i8> %r
}

; ===========================================================================
; Per-lane amount.  Word lanes have a per-lane register shift, so this is just
; one instruction per lane.  Sub-word lanes scalarize; the model rounds the
; 2-lane cases up, because over-charging an op that scalarizes is harmless while
; under-charging it is what let the vectorizer widen loops that lose.
; ===========================================================================

; Word lanes: exact -- one asl(Rd,Rs) per lane.
; COST: Cost Model: Found an estimated cost of 2 for instruction:   %r = shl <2 x i32>
; ASM-LABEL: shl_v2i32_var:
; ASM-DAG: asl(r0,r2)
; ASM-DAG: asl(r1,r3)
define <2 x i32> @shl_v2i32_var(<2 x i32> %a, <2 x i32> %b) {
  %r = shl <2 x i32> %a, %b
  ret <2 x i32> %r
}

; Halfword lanes: 4 per lane.  Real sequence is 14 instructions for v4i16.
; COST: Cost Model: Found an estimated cost of 16 for instruction:   %r = lshr <4 x i16>
; ASM-LABEL: lshr_v4i16_var:
; ASM: extractu
define <4 x i16> @lshr_v4i16_var(<4 x i16> %a, <4 x i16> %b) {
  %r = lshr <4 x i16> %a, %b
  ret <4 x i16> %r
}

; COST: Cost Model: Found an estimated cost of 8 for instruction:   %r = shl <2 x i16>
; ASM-LABEL: shl_v2i16_var:
; ASM: bitsplit
define <2 x i16> @shl_v2i16_var(<2 x i16> %a, <2 x i16> %b) {
  %r = shl <2 x i16> %a, %b
  ret <2 x i16> %r
}

; Byte lanes: 5 per lane.  Real sequence for v8i8 is 40 instructions.
; COST: Cost Model: Found an estimated cost of 40 for instruction:   %r = shl <8 x i8>
; ASM-LABEL: shl_v8i8_var:
; ASM: extractu
define <8 x i8> @shl_v8i8_var(<8 x i8> %a, <8 x i8> %b) {
  %r = shl <8 x i8> %a, %b
  ret <8 x i8> %r
}

; COST: Cost Model: Found an estimated cost of 20 for instruction:   %r = shl <4 x i8>
; ASM-LABEL: shl_v4i8_var:
; ASM: extractu
define <4 x i8> @shl_v4i8_var(<4 x i8> %a, <4 x i8> %b) {
  %r = shl <4 x i8> %a, %b
  ret <4 x i8> %r
}

; ===========================================================================
; Scalar shifts are untouched.
; ===========================================================================

; COST: Cost Model: Found an estimated cost of 1 for instruction:   %r = shl i32
; ASM-LABEL: shl_i32:
; ASM: asl(r0,r1)
define i32 @shl_i32(i32 %a, i32 %b) {
  %r = shl i32 %a, %b
  ret i32 %r
}
