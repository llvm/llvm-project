; RUN: opt -passes=loop-vectorize -mtriple=hexagon -mcpu=hexagonv83 -mattr=+audio \
; RUN:     --enable-hexagon-scalar-vectorization -S < %s | FileCheck %s

; HexagonTTIImpl::shouldMaximizeVectorBandwidth() returns false on the
; scalar-SIMD (non-HVX) path.  That makes the LoopVectorizer derive MaxVF from
; the WIDEST type in the loop rather than the smallest, which matters when
; narrow loads feed wider arithmetic:
;
;   * @mac_i16_to_i32 loads i16 but multiplies/accumulates in i32, so
;     widest = 32 and MaxVF = 64/32 = 2.  Maximizing bandwidth would have used
;     smallest = 16 for MaxVF = 4, producing <4 x i32> -- an illegal 128-bit
;     vector on scalar-SIMD whose legalization splits into 2x v2i32 and
;     re-assembles operands with scalar memuh + combine + vtrunewh, blowing up
;     register pressure.
;
;   * @add_i16 is all-i16 (smallest == widest == 16), so both formulas agree on
;     MaxVF = 64/16 = 4 and the <4 x i16> vectorization is unaffected.
;
; Both loops use naturally-aligned accesses.  That is deliberate: at align 2 a
; <2 x i16> load is two memuh plus a combine, and for @mac_i16_to_i32 that extra
; lane assembly cancels the widening -- scalar Hexagon does the whole body in
; "r0 += mpy(r4.l,r5.l)", 2 packets per element against 2 packets per element for
; the widened form.  The cost model correctly declines that, so pin the alignment
; here to keep this test about MaxVF derivation.  Misaligned narrow vector
; accesses are costed in scalar-simd-store-cost.ll and exercised end-to-end in
; LoopVectorize/Hexagon/scalar-simd-reject-unprofitable.ll.

; i16 loads feeding i32 arithmetic must stay at the native VF=2.
define i32 @mac_i16_to_i32(ptr align 8 %a, ptr align 8 %b, i32 %n) {
; CHECK-LABEL: @mac_i16_to_i32(
; CHECK: vector.body:
; CHECK-NOT: <4 x i32>
; CHECK: <2 x i32>
; CHECK-NOT: <4 x i32>
entry:
  br label %for.body

for.body:
  %i = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %acc = phi i32 [ 0, %entry ], [ %add, %for.body ]
  %pa = getelementptr inbounds i16, ptr %a, i32 %i
  %va = load i16, ptr %pa, align 8
  %sa = sext i16 %va to i32
  %pb = getelementptr inbounds i16, ptr %b, i32 %i
  %vb = load i16, ptr %pb, align 8
  %sb = sext i16 %vb to i32
  %mul = mul i32 %sa, %sb
  %add = add i32 %acc, %mul
  %inc = add nuw nsw i32 %i, 1
  %ec = icmp eq i32 %inc, %n
  br i1 %ec, label %done, label %for.body

done:
  ret i32 %add
}

; A pure-i16 loop is unaffected: widest == smallest == 16, so VF stays 4.
define void @add_i16(ptr align 8 %a, ptr align 8 %b, ptr align 8 %c, i32 %n) {
; CHECK-LABEL: @add_i16(
; CHECK: vector.body:
; CHECK: <4 x i16>
entry:
  br label %for.body

for.body:
  %i = phi i32 [ 0, %entry ], [ %inc, %for.body ]
  %pa = getelementptr inbounds i16, ptr %a, i32 %i
  %va = load i16, ptr %pa, align 8
  %pb = getelementptr inbounds i16, ptr %b, i32 %i
  %vb = load i16, ptr %pb, align 8
  %s = add i16 %va, %vb
  %pc = getelementptr inbounds i16, ptr %c, i32 %i
  store i16 %s, ptr %pc, align 8
  %inc = add nuw nsw i32 %i, 1
  %ec = icmp eq i32 %inc, %n
  br i1 %ec, label %done, label %for.body

done:
  ret void
}
