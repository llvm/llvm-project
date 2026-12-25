; Cost of vector stores on the non-HVX scalar-SIMD path, paired with the asm.
;
; Hexagon has no unaligned scalar store -- allowsMisalignedMemoryAccesses is
; false for every non-HVX vector type -- so a vector store whose alignment is
; narrower than the vector is expanded into one store per naturally-aligned
; piece.  Before HexagonTTIImpl::getMemoryOpCost handled stores, every one of
; these reported cost 1, which is what let the loop vectorizer widen byte- and
; halfword-stride loops that lose to their scalar form.
;
; Every type x alignment combination on this path is pinned below, checking the
; cost AND the instructions llc emits, so a silent drift where the cost claims
; one op but codegen produces seven fails the test.
;
; The model has three cases:
;   * a vector narrower than a 32-bit register is not held packed -- its lanes
;     live in separate registers -- so it is one store per lane, always;
;   * halfword-or-wider pieces come out of a register's .l/.h halves, which are
;     free operands, so each piece is a single store;
;   * byte pieces need a shift to extract each one, except the low byte of each
;     register holding the vector.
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
; <2 x i8> -- 16-bit vector: lanes are in separate registers, one memb each, at every alignment.
; ===========================================================================

; COST: Cost Model: Found an estimated cost of 2 for instruction:   store <2 x i8>{{.*}}align 1
; ASM-LABEL: st_v2i8_a1:
; ASM: memb(
define void @st_v2i8_a1(<2 x i8> %v, ptr %o) {
  store <2 x i8> %v, ptr %o, align 1
  ret void
}

; COST: Cost Model: Found an estimated cost of 2 for instruction:   store <2 x i8>{{.*}}align 2
; ASM-LABEL: st_v2i8_a2:
; ASM: memb(
define void @st_v2i8_a2(<2 x i8> %v, ptr %o) {
  store <2 x i8> %v, ptr %o, align 2
  ret void
}

; COST: Cost Model: Found an estimated cost of 2 for instruction:   store <2 x i8>{{.*}}align 4
; ASM-LABEL: st_v2i8_a4:
; ASM: memb(
define void @st_v2i8_a4(<2 x i8> %v, ptr %o) {
  store <2 x i8> %v, ptr %o, align 4
  ret void
}

; COST: Cost Model: Found an estimated cost of 2 for instruction:   store <2 x i8>{{.*}}align 8
; ASM-LABEL: st_v2i8_a8:
; ASM: memb(
define void @st_v2i8_a8(<2 x i8> %v, ptr %o) {
  store <2 x i8> %v, ptr %o, align 8
  ret void
}

; ===========================================================================
; <4 x i8> -- 32-bit vector in one register.
; ===========================================================================

; COST: Cost Model: Found an estimated cost of 7 for instruction:   store <4 x i8>{{.*}}align 1
; ASM-LABEL: st_v4i8_a1:
; ASM: memb(
define void @st_v4i8_a1(<4 x i8> %v, ptr %o) {
  store <4 x i8> %v, ptr %o, align 1
  ret void
}

; COST: Cost Model: Found an estimated cost of 2 for instruction:   store <4 x i8>{{.*}}align 2
; ASM-LABEL: st_v4i8_a2:
; ASM: memh(
define void @st_v4i8_a2(<4 x i8> %v, ptr %o) {
  store <4 x i8> %v, ptr %o, align 2
  ret void
}

; COST: Cost Model: Found an estimated cost of 1 for instruction:   store <4 x i8>{{.*}}align 4
; ASM-LABEL: st_v4i8_a4:
; ASM: memw(
define void @st_v4i8_a4(<4 x i8> %v, ptr %o) {
  store <4 x i8> %v, ptr %o, align 4
  ret void
}

; COST: Cost Model: Found an estimated cost of 1 for instruction:   store <4 x i8>{{.*}}align 8
; ASM-LABEL: st_v4i8_a8:
; ASM: memw(
define void @st_v4i8_a8(<4 x i8> %v, ptr %o) {
  store <4 x i8> %v, ptr %o, align 8
  ret void
}

; ===========================================================================
; <8 x i8> -- 64-bit vector in a register pair.
; ===========================================================================

; COST: Cost Model: Found an estimated cost of 14 for instruction:   store <8 x i8>{{.*}}align 1
; ASM-LABEL: st_v8i8_a1:
; ASM: memb(
define void @st_v8i8_a1(<8 x i8> %v, ptr %o) {
  store <8 x i8> %v, ptr %o, align 1
  ret void
}

; COST: Cost Model: Found an estimated cost of 4 for instruction:   store <8 x i8>{{.*}}align 2
; ASM-LABEL: st_v8i8_a2:
; ASM: memh(
define void @st_v8i8_a2(<8 x i8> %v, ptr %o) {
  store <8 x i8> %v, ptr %o, align 2
  ret void
}

; COST: Cost Model: Found an estimated cost of 2 for instruction:   store <8 x i8>{{.*}}align 4
; ASM-LABEL: st_v8i8_a4:
; ASM: memw(
define void @st_v8i8_a4(<8 x i8> %v, ptr %o) {
  store <8 x i8> %v, ptr %o, align 4
  ret void
}

; COST: Cost Model: Found an estimated cost of 1 for instruction:   store <8 x i8>{{.*}}align 8
; ASM-LABEL: st_v8i8_a8:
; ASM: memd(
define void @st_v8i8_a8(<8 x i8> %v, ptr %o) {
  store <8 x i8> %v, ptr %o, align 8
  ret void
}

; ===========================================================================
; <2 x i16> -- 32-bit vector in one register.
; ===========================================================================

; COST: Cost Model: Found an estimated cost of 7 for instruction:   store <2 x i16>{{.*}}align 1
; ASM-LABEL: st_v2i16_a1:
; ASM: memb(
define void @st_v2i16_a1(<2 x i16> %v, ptr %o) {
  store <2 x i16> %v, ptr %o, align 1
  ret void
}

; COST: Cost Model: Found an estimated cost of 2 for instruction:   store <2 x i16>{{.*}}align 2
; ASM-LABEL: st_v2i16_a2:
; ASM: memh(
define void @st_v2i16_a2(<2 x i16> %v, ptr %o) {
  store <2 x i16> %v, ptr %o, align 2
  ret void
}

; COST: Cost Model: Found an estimated cost of 1 for instruction:   store <2 x i16>{{.*}}align 4
; ASM-LABEL: st_v2i16_a4:
; ASM: memw(
define void @st_v2i16_a4(<2 x i16> %v, ptr %o) {
  store <2 x i16> %v, ptr %o, align 4
  ret void
}

; COST: Cost Model: Found an estimated cost of 1 for instruction:   store <2 x i16>{{.*}}align 8
; ASM-LABEL: st_v2i16_a8:
; ASM: memw(
define void @st_v2i16_a8(<2 x i16> %v, ptr %o) {
  store <2 x i16> %v, ptr %o, align 8
  ret void
}

; ===========================================================================
; <4 x i16> -- 64-bit vector in a register pair. align 2 is the shape of a 16-bit copy loop.
; ===========================================================================

; COST: Cost Model: Found an estimated cost of 14 for instruction:   store <4 x i16>{{.*}}align 1
; ASM-LABEL: st_v4i16_a1:
; ASM: memb(
define void @st_v4i16_a1(<4 x i16> %v, ptr %o) {
  store <4 x i16> %v, ptr %o, align 1
  ret void
}

; COST: Cost Model: Found an estimated cost of 4 for instruction:   store <4 x i16>{{.*}}align 2
; ASM-LABEL: st_v4i16_a2:
; ASM: memh(
define void @st_v4i16_a2(<4 x i16> %v, ptr %o) {
  store <4 x i16> %v, ptr %o, align 2
  ret void
}

; COST: Cost Model: Found an estimated cost of 2 for instruction:   store <4 x i16>{{.*}}align 4
; ASM-LABEL: st_v4i16_a4:
; ASM: memw(
define void @st_v4i16_a4(<4 x i16> %v, ptr %o) {
  store <4 x i16> %v, ptr %o, align 4
  ret void
}

; COST: Cost Model: Found an estimated cost of 1 for instruction:   store <4 x i16>{{.*}}align 8
; ASM-LABEL: st_v4i16_a8:
; ASM: memd(
define void @st_v4i16_a8(<4 x i16> %v, ptr %o) {
  store <4 x i16> %v, ptr %o, align 8
  ret void
}

; ===========================================================================
; <2 x i32> -- 64-bit vector in a register pair.
; ===========================================================================

; COST: Cost Model: Found an estimated cost of 14 for instruction:   store <2 x i32>{{.*}}align 1
; ASM-LABEL: st_v2i32_a1:
; ASM: memb(
define void @st_v2i32_a1(<2 x i32> %v, ptr %o) {
  store <2 x i32> %v, ptr %o, align 1
  ret void
}

; COST: Cost Model: Found an estimated cost of 4 for instruction:   store <2 x i32>{{.*}}align 2
; ASM-LABEL: st_v2i32_a2:
; ASM: memh(
define void @st_v2i32_a2(<2 x i32> %v, ptr %o) {
  store <2 x i32> %v, ptr %o, align 2
  ret void
}

; COST: Cost Model: Found an estimated cost of 2 for instruction:   store <2 x i32>{{.*}}align 4
; ASM-LABEL: st_v2i32_a4:
; ASM: memw(
define void @st_v2i32_a4(<2 x i32> %v, ptr %o) {
  store <2 x i32> %v, ptr %o, align 4
  ret void
}

; COST: Cost Model: Found an estimated cost of 1 for instruction:   store <2 x i32>{{.*}}align 8
; ASM-LABEL: st_v2i32_a8:
; ASM: memd(
define void @st_v2i32_a8(<2 x i32> %v, ptr %o) {
  store <2 x i32> %v, ptr %o, align 8
  ret void
}

; ===========================================================================
; Scalar stores keep the generic cost -- the vector model must not reach them.
; ===========================================================================

; COST: Cost Model: Found an estimated cost of 1 for instruction:   store i32
; ASM-LABEL: st_i32:
; ASM: memw(r1+#0) = r0
define void @st_i32(i32 %v, ptr %o) {
  store i32 %v, ptr %o, align 4
  ret void
}

; A misaligned *scalar* store expands the same way a misaligned vector store
; does (4 memb + 3 lsr here) but is still priced at 1 by the generic cost.  That
; is pre-existing behaviour on the scalar path, deliberately left alone by the
; vector store model above; recorded here so the gap stays visible.  Tighten it
; only with performance data in hand.
; COST: Cost Model: Found an estimated cost of 1 for instruction:   store i32
; ASM-LABEL: st_i32_a1:
; ASM-DAG: memb(r1+#0)
; ASM-DAG: memb(r1+#3)
define void @st_i32_a1(i32 %v, ptr %o) {
  store i32 %v, ptr %o, align 1
  ret void
}

; ===========================================================================
; A uniform constant needs no lane extract: every piece is stored straight from
; the same register, or as an immediate.
; ===========================================================================

; COST: Cost Model: Found an estimated cost of 4 for instruction:   store <4 x i8> zeroinitializer
; ASM-LABEL: st_v4i8_zero_a1:
; ASM-DAG: memb(r0+#0) = #0
; ASM-DAG: memb(r0+#3) = #0
define void @st_v4i8_zero_a1(ptr %o) {
  store <4 x i8> zeroinitializer, ptr %o, align 1
  ret void
}

; COST: Cost Model: Found an estimated cost of 8 for instruction:   store <8 x i8> splat (i8 7)
; ASM-LABEL: st_v8i8_splatconst_a1:
; ASM-DAG: memb(r0+#0) = {{#7|r[0-9]+}}
; ASM-DAG: memb(r0+#7) = #7
define void @st_v8i8_splatconst_a1(ptr %o) {
  store <8 x i8> splat (i8 7), ptr %o, align 1
  ret void
}

; ===========================================================================
; Pointer-element vectors have no primitive size.  Before the store size was
; substituted, VecWidth was 0, every piece count collapsed to 0 and a <4 x ptr>
; LOAD was reported as completely FREE -- a strong bias toward vectorizing any
; loop that gathers pointers.
; ===========================================================================

; COST: Cost Model: Found an estimated cost of 4 for instruction:   %a = load <4 x ptr>
; ASM-LABEL: ld_v4ptr_a4:
; ASM: memw(
define <4 x ptr> @ld_v4ptr_a4(ptr %p) {
  %a = load <4 x ptr>, ptr %p, align 4
  ret <4 x ptr> %a
}

; COST: Cost Model: Found an estimated cost of 4 for instruction:   store <4 x ptr>
; ASM-LABEL: st_v4ptr_a4:
; ASM: memw(
define void @st_v4ptr_a4(<4 x ptr> %v, ptr %o) {
  store <4 x ptr> %v, ptr %o, align 4
  ret void
}
