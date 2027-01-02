; A narrow integer extension fed by a load, and a truncation that is only
; stored, are absorbed into the memory instruction and cost nothing:
;
;   zext i8 -> i32  of a load  ==  memub
;   sext i8 -> i32  of a load  ==  memb
;   zext i16 -> i32 of a load  ==  memuh
;   sext i16 -> i32 of a load  ==  memh
;   trunc i32 -> i8  then store  ==  memb
;   trunc i32 -> i16 then store  ==  memh
;
; HexagonTTIImpl::getInstructionCost has always reported the extend-of-load case
; as free, but the loop vectorizer prices cast recipes through
; getCastInstrCost, which returned a flat 1.  That inflated the VF=1 baseline by
; one unit per cast in the loop -- and an inflated scalar baseline is what makes
; an unprofitable vector loop look like a win.  Both entry points now consult the
; same predicates, so they cannot disagree.
;
; RUN: opt -mtriple=hexagon -mcpu=hexagonv81 \
; RUN:     --enable-hexagon-scalar-vectorization \
; RUN:     -passes='print<cost-model>' -disable-output %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=COST
;
; RUN: llc -mtriple=hexagon -mcpu=hexagonv81 \
; RUN:     -enable-hexagon-scalar-vectorization -O3 < %s \
; RUN:   | FileCheck %s --check-prefix=ASM
;
; A folded cast emits no instruction, so it is free for every cost kind -- and
; the two folds have to agree with each other, because getInstructionCost checks
; both of them for every cost kind while getCastInstrCost is what the loop
; vectorizer asks.  These RUNs pin that symmetry; before, the extension was free
; for all cost kinds while the truncation was free only for throughput.
;
; RUN: opt -mtriple=hexagon -mcpu=hexagonv81 \
; RUN:     --enable-hexagon-scalar-vectorization -cost-kind=code-size \
; RUN:     -passes='print<cost-model>' -disable-output %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=SIZE
;
; RUN: opt -mtriple=hexagon -mcpu=hexagonv81 \
; RUN:     --enable-hexagon-scalar-vectorization -cost-kind=latency \
; RUN:     -passes='print<cost-model>' -disable-output %s 2>&1 \
; RUN:   | FileCheck %s --check-prefix=LAT

; ===========================================================================
; Folded: cost 0.
; ===========================================================================

; COST-LABEL: 'zext_load_i8'
; COST: Cost Model: Found an estimated cost of 0 for instruction:   %z = zext i8
; SIZE-LABEL: 'zext_load_i8'
; SIZE: Cost Model: Found an estimated cost of 0 for instruction:   %z = zext i8
; LAT-LABEL: 'zext_load_i8'
; LAT: Cost Model: Found an estimated cost of 0 for instruction:   %z = zext i8
; ASM-LABEL: zext_load_i8:
; ASM: r0 = memub(r0+#0)
define i32 @zext_load_i8(ptr %p) {
  %a = load i8, ptr %p
  %z = zext i8 %a to i32
  ret i32 %z
}

; COST-LABEL: 'sext_load_i8'
; COST: Cost Model: Found an estimated cost of 0 for instruction:   %z = sext i8
; ASM-LABEL: sext_load_i8:
; ASM: r0 = memb(r0+#0)
define i32 @sext_load_i8(ptr %p) {
  %a = load i8, ptr %p
  %z = sext i8 %a to i32
  ret i32 %z
}

; COST-LABEL: 'zext_load_i16'
; COST: Cost Model: Found an estimated cost of 0 for instruction:   %z = zext i16
; ASM-LABEL: zext_load_i16:
; ASM: r0 = memuh(r0+#0)
define i32 @zext_load_i16(ptr %p) {
  %a = load i16, ptr %p
  %z = zext i16 %a to i32
  ret i32 %z
}

; COST-LABEL: 'sext_load_i16'
; COST: Cost Model: Found an estimated cost of 0 for instruction:   %z = sext i16
; ASM-LABEL: sext_load_i16:
; ASM: r0 = memh(r0+#0)
define i32 @sext_load_i16(ptr %p) {
  %a = load i16, ptr %p
  %z = sext i16 %a to i32
  ret i32 %z
}

; COST-LABEL: 'trunc_store_i8'
; COST: Cost Model: Found an estimated cost of 0 for instruction:   %t = trunc i32
; SIZE-LABEL: 'trunc_store_i8'
; SIZE: Cost Model: Found an estimated cost of 0 for instruction:   %t = trunc i32
; LAT-LABEL: 'trunc_store_i8'
; LAT: Cost Model: Found an estimated cost of 0 for instruction:   %t = trunc i32
; ASM-LABEL: trunc_store_i8:
; ASM: memb(r1+#0) = r0
define void @trunc_store_i8(i32 %v, ptr %p) {
  %t = trunc i32 %v to i8
  store i8 %t, ptr %p
  ret void
}

; COST-LABEL: 'trunc_store_i16'
; COST: Cost Model: Found an estimated cost of 0 for instruction:   %t = trunc i32
; ASM-LABEL: trunc_store_i16:
; ASM: memh(r1+#0) = r0
define void @trunc_store_i16(i32 %v, ptr %p) {
  %t = trunc i32 %v to i16
  store i16 %t, ptr %p
  ret void
}

; Two stores of the same truncated value still fold -- every use is a store.
; COST-LABEL: 'trunc_two_stores'
; COST: Cost Model: Found an estimated cost of 0 for instruction:   %t = trunc i32
define void @trunc_two_stores(i32 %v, ptr %p, ptr %q) {
  %t = trunc i32 %v to i8
  store i8 %t, ptr %p
  store i8 %t, ptr %q
  ret void
}

; ===========================================================================
; Not folded: cost 1.  These guard against the predicates being too loose.
; ===========================================================================

; Source is a register, not a load: a real and(r,#255).
; COST-LABEL: 'zext_reg_i8'
; COST: Cost Model: Found an estimated cost of 1 for instruction:   %z = zext i8
; SIZE-LABEL: 'zext_reg_i8'
; SIZE: Cost Model: Found an estimated cost of 1 for instruction:   %z = zext i8
; LAT-LABEL: 'zext_reg_i8'
; LAT: Cost Model: Found an estimated cost of 1 for instruction:   %z = zext i8
; ASM-LABEL: zext_reg_i8:
; ASM: r0 = and(r0,#255)
define i32 @zext_reg_i8(i32 %v) {
  %t = trunc i32 %v to i8
  %z = zext i8 %t to i32
  ret i32 %z
}

; The load has a second user, so it cannot be replaced by an extending load.
; COST-LABEL: 'zext_load_two_uses'
; COST: Cost Model: Found an estimated cost of 1 for instruction:   %z = zext i8
define i32 @zext_load_two_uses(ptr %p, ptr %q) {
  %a = load i8, ptr %p
  store i8 %a, ptr %q
  %z = zext i8 %a to i32
  ret i32 %z
}

; The truncation is also used arithmetically, so it needs a real instruction.
; COST-LABEL: 'trunc_store_and_add'
; COST: Cost Model: Found an estimated cost of 1 for instruction:   %t = trunc i32
define i8 @trunc_store_and_add(i32 %v, ptr %p) {
  %t = trunc i32 %v to i8
  store i8 %t, ptr %p
  %r = add i8 %t, 1
  ret i8 %r
}

; ===========================================================================
; Vector casts are real instructions and must keep their cost -- the scalar
; fold must not leak in when the vectorizer asks about a widened type.
; ===========================================================================

; COST-LABEL: 'zext_load_v4i8'
; COST: Cost Model: Found an estimated cost of 1 for instruction:   %z = zext <4 x i8>
; ASM-LABEL: zext_load_v4i8:
; ASM: vzxtbh
define <4 x i16> @zext_load_v4i8(ptr %p) {
  %a = load <4 x i8>, ptr %p, align 4
  %z = zext <4 x i8> %a to <4 x i16>
  ret <4 x i16> %z
}

; The predicates screen vector types themselves, not just via getCastInstrCost's
; own guard -- getInstructionCost hands them the instruction with no separate
; type operands to check, so a widened trunc-feeding-store must not fold there
; either.  Pinned under every cost kind.
; COST-LABEL: 'trunc_store_v4i16'
; COST: Cost Model: Found an estimated cost of 1 for instruction:   %t = trunc <4 x i16>
; SIZE-LABEL: 'trunc_store_v4i16'
; SIZE: Cost Model: Found an estimated cost of 1 for instruction:   %t = trunc <4 x i16>
; LAT-LABEL: 'trunc_store_v4i16'
; LAT: Cost Model: Found an estimated cost of 1 for instruction:   %t = trunc <4 x i16>
; ASM-LABEL: trunc_store_v4i16:
; ASM: vtrunehb
define void @trunc_store_v4i16(<4 x i16> %v, ptr %p) {
  %t = trunc <4 x i16> %v to <4 x i8>
  store <4 x i8> %t, ptr %p, align 4
  ret void
}

; ===========================================================================
; Widths other than i32.  The fold is about what a single memory instruction can
; do, so it is bounded by one register, not by i32 specifically.
; ===========================================================================

; memub already produces the i16 value: the extend is free.
; COST-LABEL: 'zext_load_i8_to_i16'
; COST: Cost Model: Found an estimated cost of 0 for instruction:   %z = zext i8
; ASM-LABEL: zext_load_i8_to_i16:
; ASM: r0 = memub(r0+#0)
define i16 @zext_load_i8_to_i16(ptr %p) {
  %a = load i8, ptr %p
  %z = zext i8 %a to i16
  ret i16 %z
}

; Widening past one register is NOT free -- the high word still has to be zeroed.
; COST-LABEL: 'zext_load_i8_to_i64'
; COST: Cost Model: Found an estimated cost of 1 for instruction:   %z = zext i8
; ASM-LABEL: zext_load_i8_to_i64:
; ASM-DAG: memub(
; ASM-DAG: r1 = #0
define i64 @zext_load_i8_to_i64(ptr %p) {
  %a = load i8, ptr %p
  %z = zext i8 %a to i64
  ret i64 %z
}

; Same for a sign extend into a register pair: sxtw is a real instruction.
; COST-LABEL: 'sext_load_i32_to_i64'
; COST: Cost Model: Found an estimated cost of 1 for instruction:   %z = sext i32
; ASM-LABEL: sext_load_i32_to_i64:
; ASM: {{sxtw|asr\(r0,#31\)}}
define i64 @sext_load_i32_to_i64(ptr %p) {
  %a = load i32, ptr %p
  %z = sext i32 %a to i64
  ret i64 %z
}

; Truncating out of i16 folds into memb just as well as out of i32.
; COST-LABEL: 'trunc_i16_to_i8_store'
; COST: Cost Model: Found an estimated cost of 0 for instruction:   %t = trunc i16
; ASM-LABEL: trunc_i16_to_i8_store:
; ASM: memb(r1+#0) = r0
define void @trunc_i16_to_i8_store(i16 %v, ptr %p) {
  %t = trunc i16 %v to i8
  store i8 %t, ptr %p
  ret void
}

; Narrowing out of a register pair is free too -- memb/memw just use the low
; register of the pair.
; COST-LABEL: 'trunc_i64_to_i8_store'
; COST: Cost Model: Found an estimated cost of 0 for instruction:   %t = trunc i64
; ASM-LABEL: trunc_i64_to_i8_store:
; ASM: memb(r2+#0) = r0
define void @trunc_i64_to_i8_store(i64 %v, ptr %p) {
  %t = trunc i64 %v to i8
  store i8 %t, ptr %p
  ret void
}

; COST-LABEL: 'trunc_i64_to_i32_store'
; COST: Cost Model: Found an estimated cost of 0 for instruction:   %t = trunc i64
; ASM-LABEL: trunc_i64_to_i32_store:
; ASM: memw(r2+#0) = r0
define void @trunc_i64_to_i32_store(i64 %v, ptr %p) {
  %t = trunc i64 %v to i32
  store i32 %t, ptr %p
  ret void
}

; A narrow vector extend-of-load slips through the scalar width bounds
; (16 -> 32 bits looks like a legal i16 -> i32 fold), so only the explicit vector
; screen keeps it priced.
; COST-LABEL: 'zext_load_v2i8'
; COST: Cost Model: Found an estimated cost of 1 for instruction:   %z = zext <2 x i8>
; SIZE-LABEL: 'zext_load_v2i8'
; SIZE: Cost Model: Found an estimated cost of 1 for instruction:   %z = zext <2 x i8>
define <2 x i16> @zext_load_v2i8(ptr %p) {
  %a = load <2 x i8>, ptr %p, align 2
  %z = zext <2 x i8> %a to <2 x i16>
  ret <2 x i16> %z
}

; And the matching truncate-to-store.
; COST-LABEL: 'trunc_store_v2i16'
; COST: Cost Model: Found an estimated cost of 1 for instruction:   %t = trunc <2 x i16>
; SIZE-LABEL: 'trunc_store_v2i16'
; SIZE: Cost Model: Found an estimated cost of 1 for instruction:   %t = trunc <2 x i16>
define void @trunc_store_v2i16(<2 x i16> %v, ptr %p) {
  %t = trunc <2 x i16> %v to <2 x i8>
  store <2 x i8> %t, ptr %p, align 2
  ret void
}
