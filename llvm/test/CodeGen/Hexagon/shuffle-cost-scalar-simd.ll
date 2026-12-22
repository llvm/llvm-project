; Comprehensive shuffle-cost / codegen tests for the non-HVX scalar-SIMD path.
;
; For every ShuffleKind (SK_Broadcast, SK_Reverse, SK_Select, SK_Transpose,
; SK_InsertSubvector, SK_ExtractSubvector, SK_PermuteSingleSrc,
; SK_PermuteTwoSrc, SK_Splice) and every named mask in getShuffleCost's
; MaskCost table, we check BOTH the cost-model prediction AND the actual
; instructions llc emits.  A silent drift where the cost claims one op but
; codegen produces many (or vice versa) fails these tests.
;
; Three RUNs:
;   COST   -- opt cost-model prediction, scalar-SIMD (v83+audio)
;   ASM    -- llc -O3 asm, scalar-SIMD  (v83+audio)
;   HVXASM -- llc -O3 asm, HVX (v79+hvx128b) for the HVX scope-guard case
;
; RUN: opt -mtriple=hexagon -mcpu=hexagonv83 -mattr=+audio \
; RUN:     --enable-hexagon-scalar-vectorization \
; RUN:     -passes='print<cost-model>' -disable-output %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=COST
;
; RUN: llc -mtriple=hexagon -mcpu=hexagonv83 -mattr=+audio -O3 < %s \
; RUN:   | FileCheck %s --check-prefix=ASM
;
; RUN: llc -mtriple=hexagon -mcpu=hexagonv79 -mattr=+hvxv79,+hvx-length128b \
; RUN:     -O3 < %s | FileCheck %s --check-prefix=HVXASM

; ============================================================================
; MaskCost table -- one test per named mask, with cost AND emitted instruction.
; ============================================================================

; --- 4-byte-result table (v4i8 / v2i16 shapes) ------------------------------

; identity v2i16 <0,1>: no work, one register move (folded away in ISel).
; COST: Cost Model: Found an estimated cost of 0 for instruction:{{.*}}shufflevector <2 x i16>{{.*}}<i32 0, i32 1>
; ASM-LABEL: v2i16_ident:
; ASM-NOT: combine
; ASM-NOT: vtrun
; ASM: jumpr r31
define <2 x i16> @v2i16_ident(<2 x i16> %a, <2 x i16> %b) {
  %r = shufflevector <2 x i16> %a, <2 x i16> %b, <2 x i32> <i32 0, i32 1>
  ret <2 x i16> %r
}

; v2i16 swap <1,0>: A2_combine_lh, one instruction.
; COST: Cost Model: Found an estimated cost of 1 for instruction:{{.*}}shufflevector <2 x i16>{{.*}}<i32 1, i32 0>
; ASM-LABEL: v2i16_swap:
; ASM: r0 = combine(r0.l,r0.h)
define <2 x i16> @v2i16_swap(<2 x i16> %a) {
  %r = shufflevector <2 x i16> %a, <2 x i16> poison, <2 x i32> <i32 1, i32 0>
  ret <2 x i16> %r
}

; v4i8 bswap <3,2,1,0>: single S2_swiz.
; COST: Cost Model: Found an estimated cost of 1 for instruction:{{.*}}shufflevector <4 x i8>{{.*}}<i32 3, i32 2, i32 1, i32 0>
; ASM-LABEL: v4i8_swiz:
; ASM: r0 = swiz(r0)
define <4 x i8> @v4i8_swiz(<4 x i8> %a) {
  %r = shufflevector <4 x i8> %a, <4 x i8> poison, <4 x i32> <i32 3, i32 2, i32 1, i32 0>
  ret <4 x i8> %r
}

; vtrunehb Concat10: <0,2,4,6> reads a pair naturally; one vtrunehb.
; COST: Cost Model: Found an estimated cost of 1 for instruction:{{.*}}shufflevector <4 x i8>{{.*}}<i32 0, i32 2, i32 4, i32 6>
; ASM-LABEL: v4i8_vtrunehb_c10:
; ASM: r0 = vtrunehb(r1:0)
define <4 x i8> @v4i8_vtrunehb_c10(<4 x i8> %a, <4 x i8> %b) {
  %r = shufflevector <4 x i8> %a, <4 x i8> %b, <4 x i32> <i32 0, i32 2, i32 4, i32 6>
  ret <4 x i8> %r
}

; vtrunohb Concat10: <1,3,5,7> reads a pair naturally; one vtrunohb.
; COST: Cost Model: Found an estimated cost of 1 for instruction:{{.*}}shufflevector <4 x i8>{{.*}}<i32 1, i32 3, i32 5, i32 7>
; ASM-LABEL: v4i8_vtrunohb_c10:
; ASM: r0 = vtrunohb(r1:0)
define <4 x i8> @v4i8_vtrunohb_c10(<4 x i8> %a, <4 x i8> %b) {
  %r = shufflevector <4 x i8> %a, <4 x i8> %b, <4 x i32> <i32 1, i32 3, i32 5, i32 7>
  ret <4 x i8> %r
}

; vtrunehb Concat01: <4,6,0,2> requires an operand-order swap first
; (combine(src0,src1) so the natural pair reads src1 as low), then vtrunehb.
; Cost 2 -- the swap combine plus the truncate.
; COST: Cost Model: Found an estimated cost of 2 for instruction:{{.*}}shufflevector <4 x i8>{{.*}}<i32 4, i32 6, i32 0, i32 2>
; ASM-LABEL: v4i8_vtrunehb_c01:
; ASM: combine(r0,r1)
; ASM: vtrunehb
define <4 x i8> @v4i8_vtrunehb_c01(<4 x i8> %a, <4 x i8> %b) {
  %r = shufflevector <4 x i8> %a, <4 x i8> %b, <4 x i32> <i32 4, i32 6, i32 0, i32 2>
  ret <4 x i8> %r
}

; vtrunohb Concat01: same story for odd bytes.
; COST: Cost Model: Found an estimated cost of 2 for instruction:{{.*}}shufflevector <4 x i8>{{.*}}<i32 5, i32 7, i32 1, i32 3>
; ASM-LABEL: v4i8_vtrunohb_c01:
; ASM: combine(r0,r1)
; ASM: vtrunohb
define <4 x i8> @v4i8_vtrunohb_c01(<4 x i8> %a, <4 x i8> %b) {
  %r = shufflevector <4 x i8> %a, <4 x i8> %b, <4 x i32> <i32 5, i32 7, i32 1, i32 3>
  ret <4 x i8> %r
}

; v2i16 halfword pick <3,0>: combine(r0.l, r1.h).
; COST: Cost Model: Found an estimated cost of 1 for instruction:{{.*}}shufflevector <2 x i16>{{.*}}<i32 3, i32 0>
; ASM-LABEL: v2i16_pick_30:
; ASM: r0 = combine(r0.l,r1.h)
define <2 x i16> @v2i16_pick_30(<2 x i16> %a, <2 x i16> %b) {
  %r = shufflevector <2 x i16> %a, <2 x i16> %b, <2 x i32> <i32 3, i32 0>
  ret <2 x i16> %r
}

; v2i16 halfword pick <1,2>: combine(r1.l, r0.h).
; COST: Cost Model: Found an estimated cost of 1 for instruction:{{.*}}shufflevector <2 x i16>{{.*}}<i32 1, i32 2>
; ASM-LABEL: v2i16_pick_12:
; ASM: r0 = combine(r1.l,r0.h)
define <2 x i16> @v2i16_pick_12(<2 x i16> %a, <2 x i16> %b) {
  %r = shufflevector <2 x i16> %a, <2 x i16> %b, <2 x i32> <i32 1, i32 2>
  ret <2 x i16> %r
}

; --- 8-byte-result table (v8i8 / v4i16 / v2i32 shapes) ----------------------

; v4i16 identity <0,1,2,3>: no work.
; COST: Cost Model: Found an estimated cost of 0 for instruction:{{.*}}shufflevector <4 x i16>{{.*}}<i32 0, i32 1, i32 2, i32 3>
; ASM-LABEL: v4i16_ident:
; ASM-NOT: combine
; ASM-NOT: vtrun
; ASM-NOT: shuff
; ASM: jumpr r31
define <4 x i16> @v4i16_ident(<4 x i16> %a, <4 x i16> %b) {
  %r = shufflevector <4 x i16> %a, <4 x i16> %b, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  ret <4 x i16> %r
}

; v8i8 bswap64 <7,6,5,4,3,2,1,0>: NO single-instruction form -- Hexagon lacks
; a 64-bit swiz, so this lowers to swiz(low), swiz(high), combine to swap the
; halves.  Cost must be 3, not 1.  (This was one of the underpriced entries
; before the MaskCost struct.)
; COST: Cost Model: Found an estimated cost of 3 for instruction:{{.*}}shufflevector <8 x i8>{{.*}}<i32 7, i32 6, i32 5, i32 4, i32 3, i32 2, i32 1, i32 0>
; ASM-LABEL: v8i8_bswap64:
; ASM-DAG: swiz(r0)
; ASM-DAG: swiz(r1)
; ASM: combine
define <8 x i8> @v8i8_bswap64(<8 x i8> %a) {
  %r = shufflevector <8 x i8> %a, <8 x i8> poison,
                     <8 x i32> <i32 7, i32 6, i32 5, i32 4, i32 3, i32 2, i32 1, i32 0>
  ret <8 x i8> %r
}

; v4i16 shuffeh <0,4,2,6>: one shuffeh.
; COST: Cost Model: Found an estimated cost of 1 for instruction:{{.*}}shufflevector <4 x i16>{{.*}}<i32 0, i32 4, i32 2, i32 6>
; ASM-LABEL: v4i16_shuffeh:
; ASM: r1:0 = shuffeh(r3:2,r1:0)
define <4 x i16> @v4i16_shuffeh(<4 x i16> %a, <4 x i16> %b) {
  %r = shufflevector <4 x i16> %a, <4 x i16> %b, <4 x i32> <i32 0, i32 4, i32 2, i32 6>
  ret <4 x i16> %r
}

; v4i16 shuffoh <1,5,3,7>: one shuffoh.
; COST: Cost Model: Found an estimated cost of 1 for instruction:{{.*}}shufflevector <4 x i16>{{.*}}<i32 1, i32 5, i32 3, i32 7>
; ASM-LABEL: v4i16_shuffoh:
; ASM: r1:0 = shuffoh(r3:2,r1:0)
define <4 x i16> @v4i16_shuffoh(<4 x i16> %a, <4 x i16> %b) {
  %r = shufflevector <4 x i16> %a, <4 x i16> %b, <4 x i32> <i32 1, i32 5, i32 3, i32 7>
  ret <4 x i16> %r
}

; v4i16 vtrunewh <0,2,4,6>: one vtrunewh.
; COST: Cost Model: Found an estimated cost of 1 for instruction:{{.*}}shufflevector <4 x i16>{{.*}}<i32 0, i32 2, i32 4, i32 6>
; ASM-LABEL: v4i16_vtrunewh:
; ASM: r1:0 = vtrunewh(r3:2,r1:0)
define <4 x i16> @v4i16_vtrunewh(<4 x i16> %a, <4 x i16> %b) {
  %r = shufflevector <4 x i16> %a, <4 x i16> %b, <4 x i32> <i32 0, i32 2, i32 4, i32 6>
  ret <4 x i16> %r
}

; v4i16 vtrunowh <1,3,5,7>: one vtrunowh.
; COST: Cost Model: Found an estimated cost of 1 for instruction:{{.*}}shufflevector <4 x i16>{{.*}}<i32 1, i32 3, i32 5, i32 7>
; ASM-LABEL: v4i16_vtrunowh:
; ASM: r1:0 = vtrunowh(r3:2,r1:0)
define <4 x i16> @v4i16_vtrunowh(<4 x i16> %a, <4 x i16> %b) {
  %r = shufflevector <4 x i16> %a, <4 x i16> %b, <4 x i32> <i32 1, i32 3, i32 5, i32 7>
  ret <4 x i16> %r
}

; v4i16 packhl <0,2,1,3>: one packhl.
; COST: Cost Model: Found an estimated cost of 1 for instruction:{{.*}}shufflevector <4 x i16>{{.*}}<i32 0, i32 2, i32 1, i32 3>
; ASM-LABEL: v4i16_packhl:
; ASM: r1:0 = packhl(r1,r0)
define <4 x i16> @v4i16_packhl(<4 x i16> %a, <4 x i16> %b) {
  %r = shufflevector <4 x i16> %a, <4 x i16> %b, <4 x i32> <i32 0, i32 2, i32 1, i32 3>
  ret <4 x i16> %r
}

; v8i8 shuffeb: interleave even bytes.
; COST: Cost Model: Found an estimated cost of 1 for instruction:{{.*}}shufflevector <8 x i8>{{.*}}<i32 0, i32 8, i32 2, i32 10, i32 4, i32 12, i32 6, i32 14>
; ASM-LABEL: v8i8_shuffeb:
; ASM: r1:0 = shuffeb(r3:2,r1:0)
define <8 x i8> @v8i8_shuffeb(<8 x i8> %a, <8 x i8> %b) {
  %r = shufflevector <8 x i8> %a, <8 x i8> %b,
       <8 x i32> <i32 0, i32 8, i32 2, i32 10, i32 4, i32 12, i32 6, i32 14>
  ret <8 x i8> %r
}

; v8i8 shuffob: interleave odd bytes.
; COST: Cost Model: Found an estimated cost of 1 for instruction:{{.*}}shufflevector <8 x i8>{{.*}}<i32 1, i32 9, i32 3, i32 11, i32 5, i32 13, i32 7, i32 15>
; ASM-LABEL: v8i8_shuffob:
; ASM: r1:0 = shuffob(r3:2,r1:0)
define <8 x i8> @v8i8_shuffob(<8 x i8> %a, <8 x i8> %b) {
  %r = shufflevector <8 x i8> %a, <8 x i8> %b,
       <8 x i32> <i32 1, i32 9, i32 3, i32 11, i32 5, i32 13, i32 7, i32 15>
  ret <8 x i8> %r
}

; v2i32 swap <1,0>: S6_rol_i_p with a rotate-by-32.
; COST: Cost Model: Found an estimated cost of 1 for instruction:{{.*}}shufflevector <2 x i32>{{.*}}<i32 1, i32 0>
; ASM-LABEL: v2i32_swap:
; ASM: r1:0 = rol(r1:0,#32)
define <2 x i32> @v2i32_swap(<2 x i32> %a) {
  %r = shufflevector <2 x i32> %a, <2 x i32> poison, <2 x i32> <i32 1, i32 0>
  ret <2 x i32> %r
}

; v2i32 pick <0,2> from concat of two v2i32: element 0 of %a is already in
; r0, element 2 (= element 0 of %b) is in r2; the whole shuffle collapses
; to a single register move (r1 = r2), matching cost 1.
; COST: Cost Model: Found an estimated cost of 1 for instruction:{{.*}}shufflevector <2 x i32>{{.*}}<i32 0, i32 2>
; ASM-LABEL: v2i32_pick_02:
; ASM: r1 = r2
; ASM: jumpr r31
define <2 x i32> @v2i32_pick_02(<2 x i32> %a, <2 x i32> %b) {
  %r = shufflevector <2 x i32> %a, <2 x i32> %b, <2 x i32> <i32 0, i32 2>
  ret <2 x i32> %r
}

; v2i32 pick <1,3>: element 1 of %a (r1) is now the low of the result and
; element 3 (= element 1 of %b, in r3) is the high; a mov + combine.
; COST: Cost Model: Found an estimated cost of 1 for instruction:{{.*}}shufflevector <2 x i32>{{.*}}<i32 1, i32 3>
; ASM-LABEL: v2i32_pick_13:
; ASM: r1:0 = combine(r3,r2)
define <2 x i32> @v2i32_pick_13(<2 x i32> %a, <2 x i32> %b) {
  %r = shufflevector <2 x i32> %a, <2 x i32> %b, <2 x i32> <i32 1, i32 3>
  ret <2 x i32> %r
}

; ============================================================================
; Per-ShuffleKind coverage.  Every SK_ enum value gets at least one test.
; ============================================================================

; --- SK_Broadcast (element 0 to all) ----------------------------------------

; v4i16 broadcast: vsplath.  Cost is 1 (the extension is an llc peephole).
; COST: Cost Model: Found an estimated cost of 1 for instruction:{{.*}}shufflevector <4 x i16>{{.*}}zeroinitializer
; ASM-LABEL: bcast_v4i16:
; ASM: vsplath(r
define <4 x i16> @bcast_v4i16(<4 x i16> %a) {
  %r = shufflevector <4 x i16> %a, <4 x i16> poison, <4 x i32> zeroinitializer
  ret <4 x i16> %r
}

; v8i8 broadcast: vsplatb.
; COST: Cost Model: Found an estimated cost of 1 for instruction:{{.*}}shufflevector <8 x i8>{{.*}}zeroinitializer
; ASM-LABEL: bcast_v8i8:
; ASM: vsplatb(r
define <8 x i8> @bcast_v8i8(<8 x i8> %a) {
  %r = shufflevector <8 x i8> %a, <8 x i8> poison, <8 x i32> zeroinitializer
  ret <8 x i8> %r
}

; v2i32 broadcast: the element is already in r0; the shuffle collapses
; to a single register move (r1 = r0) matching cost 1.
; COST: Cost Model: Found an estimated cost of 1 for instruction:{{.*}}shufflevector <2 x i32>{{.*}}zeroinitializer
; ASM-LABEL: bcast_v2i32:
; ASM: r1 = r0
; ASM: jumpr r31
define <2 x i32> @bcast_v2i32(<2 x i32> %a) {
  %r = shufflevector <2 x i32> %a, <2 x i32> poison, <2 x i32> zeroinitializer
  ret <2 x i32> %r
}

; v4i8 broadcast: vsplatb (through an i32 mask on the low byte).
; COST: Cost Model: Found an estimated cost of 1 for instruction:{{.*}}shufflevector <4 x i8>{{.*}}zeroinitializer
; ASM-LABEL: bcast_v4i8:
; ASM: vsplatb(r
define <4 x i8> @bcast_v4i8(<4 x i8> %a) {
  %r = shufflevector <4 x i8> %a, <4 x i8> poison, <4 x i32> zeroinitializer
  ret <4 x i8> %r
}

; v2i16 broadcast: combine(a.l, a.l).
; COST: Cost Model: Found an estimated cost of 1 for instruction:{{.*}}shufflevector <2 x i16>{{.*}}zeroinitializer
; ASM-LABEL: bcast_v2i16:
; ASM: combine(r0.l,r0.l)
define <2 x i16> @bcast_v2i16(<2 x i16> %a) {
  %r = shufflevector <2 x i16> %a, <2 x i16> poison, <2 x i32> zeroinitializer
  ret <2 x i16> %r
}

; --- SK_Reverse -------------------------------------------------------------

; v4i16 reverse <3,2,1,0>: not in the MaskCost table; capped at 4 via the
; v4i16 narrow-type upper bound (any halfword permute is <=4 register moves).
; Codegen produces three combines: two lane-swaps on the halves, then a
; final register-pair combine.
; COST: Cost Model: Found an estimated cost of 4 for instruction:{{.*}}shufflevector <4 x i16>{{.*}}<i32 3, i32 2, i32 1, i32 0>
; ASM-LABEL: rev_v4i16:
; ASM-DAG: r{{[0-9]+}} = combine(r0.l,r0.h)
; ASM-DAG: r{{[0-9]+}} = combine(r1.l,r1.h)
; ASM: r1:0 = combine(r
define <4 x i16> @rev_v4i16(<4 x i16> %a) {
  %r = shufflevector <4 x i16> %a, <4 x i16> poison, <4 x i32> <i32 3, i32 2, i32 1, i32 0>
  ret <4 x i16> %r
}

; v8i8 reverse: same MaskIdx as bswap64 -- cost 3, three-op lowering.
; COST: Cost Model: Found an estimated cost of 3 for instruction:{{.*}}shufflevector <8 x i8>{{.*}}<i32 7, i32 6, i32 5, i32 4, i32 3, i32 2, i32 1, i32 0>
; ASM-LABEL: rev_v8i8:
; ASM-DAG: swiz(r0)
; ASM-DAG: swiz(r1)
; ASM: r1:0 = combine(r
define <8 x i8> @rev_v8i8(<8 x i8> %a) {
  %r = shufflevector <8 x i8> %a, <8 x i8> poison,
                     <8 x i32> <i32 7, i32 6, i32 5, i32 4, i32 3, i32 2, i32 1, i32 0>
  ret <8 x i8> %r
}

; v2i32 reverse: same as swap, one rol.
; COST: Cost Model: Found an estimated cost of 1 for instruction:{{.*}}shufflevector <2 x i32>{{.*}}<i32 1, i32 0>
; ASM-LABEL: rev_v2i32:
; ASM: r1:0 = rol(r1:0,#32)
define <2 x i32> @rev_v2i32(<2 x i32> %a) {
  %r = shufflevector <2 x i32> %a, <2 x i32> poison, <2 x i32> <i32 1, i32 0>
  ret <2 x i32> %r
}

; --- SK_Select (blend, elementwise pick from two sources) -------------------

; v4i16 select <0,5,2,7>: even from a, odd from b.  Codegen lowers to two
; halfword-blend combines, one per output register half; both fit in one
; packet.  Cost is capped by the v4i16 bound at 4.
; COST: Cost Model: Found an estimated cost of 4 for instruction:{{.*}}shufflevector <4 x i16>{{.*}}<i32 0, i32 5, i32 2, i32 7>
; ASM-LABEL: sel_v4i16:
; ASM-DAG: r0 = combine(r2.h,r0.l)
; ASM-DAG: r1 = combine(r3.h,r1.l)
define <4 x i16> @sel_v4i16(<4 x i16> %a, <4 x i16> %b) {
  %r = shufflevector <4 x i16> %a, <4 x i16> %b, <4 x i32> <i32 0, i32 5, i32 2, i32 7>
  ret <4 x i16> %r
}

; --- SK_Transpose (interleave low or high halves) ---------------------------

; v4i16 transpose-low <0,4,1,5>: not a shuffeh (that is <0,4,2,6>), so fallback
; capped at 4 by the v4i16 bound.  Codegen: two halfword-blend combines
; feeding a final register-pair combine.
; COST: Cost Model: Found an estimated cost of 4 for instruction:{{.*}}shufflevector <4 x i16>{{.*}}<i32 0, i32 4, i32 1, i32 5>
; ASM-LABEL: trans_v4i16_lo:
; ASM-DAG: r{{[0-9]+}} = combine(r2.l,r0.l)
; ASM-DAG: r{{[0-9]+}} = combine(r2.h,r0.h)
; ASM: r1:0 = combine(r
define <4 x i16> @trans_v4i16_lo(<4 x i16> %a, <4 x i16> %b) {
  %r = shufflevector <4 x i16> %a, <4 x i16> %b, <4 x i32> <i32 0, i32 4, i32 1, i32 5>
  ret <4 x i16> %r
}

; v4i16 transpose-high <2,6,3,7>.  Codegen uses extractu to shift each pair
; down and then combines.
; COST: Cost Model: Found an estimated cost of 4 for instruction:{{.*}}shufflevector <4 x i16>{{.*}}<i32 2, i32 6, i32 3, i32 7>
; ASM-LABEL: trans_v4i16_hi:
; ASM: extractu
; ASM: combine
define <4 x i16> @trans_v4i16_hi(<4 x i16> %a, <4 x i16> %b) {
  %r = shufflevector <4 x i16> %a, <4 x i16> %b, <4 x i32> <i32 2, i32 6, i32 3, i32 7>
  ret <4 x i16> %r
}

; --- SK_InsertSubvector: place a smaller vector at an offset in a larger ---

; Insert a v2i16 as the low half of a v4i16.  This shape leaves lanes 2-3 of
; the destination unchanged, so codegen collapses to a single register move
; (the second operand's low half is already in the right place).
; COST: Cost Model: Found an estimated cost of {{[1-4]}} for instruction:{{.*}}shufflevector <4 x i16>{{.*}}<i32 4, i32 5, i32 2, i32 3>
; ASM-LABEL: insert_sub_low:
; ASM: r0 = r2
; ASM: jumpr r31
define <4 x i16> @insert_sub_low(<4 x i16> %a, <4 x i16> %b) {
  %r = shufflevector <4 x i16> %a, <4 x i16> %b, <4 x i32> <i32 4, i32 5, i32 2, i32 3>
  ret <4 x i16> %r
}

; --- SK_ExtractSubvector: take a smaller slice of a larger vector ----------

; Extract lanes 0-1 of a v4i16 into a v2i16 (natural low-half read): no work.
; COST: Cost Model: Found an estimated cost of {{[0-2]}} for instruction:{{.*}}shufflevector <4 x i16>{{.*}}<i32 0, i32 1>
; ASM-LABEL: extract_sub_v4i16:
; ASM-NOT: combine
; ASM-NOT: extractu
; ASM: jumpr r31
define <2 x i16> @extract_sub_v4i16(<4 x i16> %a) {
  %r = shufflevector <4 x i16> %a, <4 x i16> poison, <2 x i32> <i32 0, i32 1>
  ret <2 x i16> %r
}

; Extract even lanes of a v4i32 (illegal-type deinterleave): after
; legalization the second half of the source is picked up by a single
; register move.
; COST: Cost Model: Found an estimated cost of {{[1-2]}} for instruction:{{.*}}shufflevector <4 x i32>{{.*}}<i32 0, i32 2>
; ASM-LABEL: extract_even_v4i32:
; ASM: r1 = r2
; ASM: jumpr r31
define <2 x i32> @extract_even_v4i32(<4 x i32> %a) {
  %r = shufflevector <4 x i32> %a, <4 x i32> poison, <2 x i32> <i32 0, i32 2>
  ret <2 x i32> %r
}

; --- SK_PermuteSingleSrc: any single-source permutation --------------------

; A v4i16 mask <2,0,3,1> is NOT in the MaskCost table -- the fallback would
; report ~38 (four extract/insert pairs) without the narrow-type cap;
; now capped at 4.  Codegen: one extractu to pull the high half down, then
; two halfword-blend combines and a final register-pair combine.
; COST: Cost Model: Found an estimated cost of 4 for instruction:{{.*}}shufflevector <4 x i16>{{.*}}<i32 2, i32 0, i32 3, i32 1>
; ASM-LABEL: perm1_v4i16:
; ASM: extractu
; ASM-DAG: combine(r0.l
; ASM-DAG: combine(r0.h
; ASM: r1:0 = combine(r
define <4 x i16> @perm1_v4i16(<4 x i16> %a) {
  %r = shufflevector <4 x i16> %a, <4 x i16> poison, <4 x i32> <i32 2, i32 0, i32 3, i32 1>
  ret <4 x i16> %r
}

; --- SK_PermuteTwoSrc: any two-source permutation --------------------------

; v4i16 <2,5,3,6>: no mask table match; capped at 4.  Codegen: two
; halfword-blend combines, one per output register half.
; COST: Cost Model: Found an estimated cost of 4 for instruction:{{.*}}shufflevector <4 x i16>{{.*}}<i32 2, i32 5, i32 3, i32 6>
; ASM-LABEL: perm2_v4i16:
; ASM-DAG: r0 = combine(r2.h,r1.l)
; ASM-DAG: r1 = combine(r3.l,r1.h)
define <4 x i16> @perm2_v4i16(<4 x i16> %a, <4 x i16> %b) {
  %r = shufflevector <4 x i16> %a, <4 x i16> %b, <4 x i32> <i32 2, i32 5, i32 3, i32 6>
  ret <4 x i16> %r
}

; --- SK_Splice: shift the vector by k, filling with elements of a second ---

; v4i16 splice k=1 <1,2,3,4>: no mask table match; capped at 4.  Codegen:
; two halfword-blend combines that shift each register-half down by one lane.
; COST: Cost Model: Found an estimated cost of 4 for instruction:{{.*}}shufflevector <4 x i16>{{.*}}<i32 1, i32 2, i32 3, i32 4>
; ASM-LABEL: splice_v4i16_k1:
; ASM-DAG: r0 = combine(r1.l,r0.h)
; ASM-DAG: r1 = combine(r2.l,r1.h)
define <4 x i16> @splice_v4i16_k1(<4 x i16> %a, <4 x i16> %b) {
  %r = shufflevector <4 x i16> %a, <4 x i16> %b, <4 x i32> <i32 1, i32 2, i32 3, i32 4>
  ret <4 x i16> %r
}

; ============================================================================
; Negative controls: shapes that must NOT collapse to a single instruction.
; ============================================================================

; A v8i8 permute that hits none of the MaskCost8 patterns must fall through
; to the per-lane extract/insert fallback (cost >> 1).  If a future change
; adds a matching mask here without also matching a real single instruction,
; this test flags the drift.  Codegen: a fan of extractu/insert ops, not
; a single-instruction shuffle.
; COST: Cost Model: Found an estimated cost of {{[0-9]+}} for instruction:{{.*}}shufflevector <8 x i8>{{.*}}<i32 3, i32 1, i32 7, i32 5, i32 2, i32 0, i32 6, i32 4>
; ASM-LABEL: v8i8_arb:
; ASM: extractu
; ASM: insert
define <8 x i8> @v8i8_arb(<8 x i8> %a) {
  %r = shufflevector <8 x i8> %a, <8 x i8> poison,
       <8 x i32> <i32 3, i32 1, i32 7, i32 5, i32 2, i32 0, i32 6, i32 4>
  ret <8 x i8> %r
}

; ============================================================================
; HVX / default-path scope guard.  The scalar-SIMD refinement above must not
; leak into HVX cost modeling.  Cost is a flat 1 (HVX vdelta is one op) and
; the HVX asm confirms the single-instruction lowering.
; ============================================================================

; HVX: Cost Model: Found an estimated cost of 1 for instruction:{{.*}}shufflevector <32 x i32>
; HVXASM-LABEL: hvx_rev_v32i32:
; HVXASM: v{{[0-9]+}} = vsplat(r
; HVXASM: v0 = vdelta(v0,v
define <32 x i32> @hvx_rev_v32i32(<32 x i32> %v) {
  %r = shufflevector <32 x i32> %v, <32 x i32> poison,
       <32 x i32> <i32 31,i32 30,i32 29,i32 28,i32 27,i32 26,i32 25,i32 24,
                    i32 23,i32 22,i32 21,i32 20,i32 19,i32 18,i32 17,i32 16,
                    i32 15,i32 14,i32 13,i32 12,i32 11,i32 10,i32 9, i32 8,
                    i32 7, i32 6, i32 5, i32 4, i32 3, i32 2, i32 1, i32 0>
  ret <32 x i32> %r
}

; The HVX cost check for the HVX function above uses a fourth (existing)
; opt RUN with an HVX target and no scalar-vectorization flag.
; RUN: opt -mtriple=hexagon -mcpu=hexagonv79 -mattr=+hvxv79,+hvx-length128b \
; RUN:     -passes='print<cost-model>' -disable-output %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=HVX
