; The scalar-SIMD cost model must reject loops whose widened form loses to the
; scalar one, and must keep accepting the ones that win.
;
; RUN: opt -mtriple=hexagon -mcpu=hexagonv81 --enable-hexagon-scalar-vectorization \
; RUN:     -passes=loop-vectorize -S < %s | FileCheck %s

; ===========================================================================
; Reject: an 8-bit bilinear interpolation loop (the H.264 chroma motion
; compensation filter), which got slower when it was vectorized.
;
;   for (x = 0; x < w; x++, r++) {
;     pred = (8-xfrac)*(8-yfrac)*r[0]      +  xfrac*(8-yfrac)*r[1]
;          + (8-xfrac)* yfrac   *r[stride] +  xfrac* yfrac   *r[stride+1];
;     pred_blk[x] = (unsigned char)((pred + 32) >> 6);
;   }
;
; At VF=4 the vectorizer narrows this to <4 x i16>.  The four widening
; multiplies cost 3 each (2 vmpyh + vtrunewh), the align-1 <4 x i8> store costs
; 7 (4 memb + 3 lsr), and on the scalar side the zext-of-load and the
; trunc-to-store are free (memub / memb).  With those costs VF=4 is 82, or 20.5
; per lane, against 20 for the scalar loop:
; i.e. not profitable, and the loop stays scalar.
; ===========================================================================

; CHECK-LABEL: @bilinear_u8(
; CHECK-NOT: <2 x i16>
; CHECK-NOT: <4 x i16>
; CHECK-NOT: <2 x i8>
; CHECK-NOT: <4 x i8>
; CHECK: ret void
define void @bilinear_u8(ptr noalias %pred_blk, i32 %w, i32 %xfrac,
                             i32 %yfrac, ptr noalias %r, i32 %stride) {
entry:
  %cmp = icmp eq i32 %w, 0
  br i1 %cmp, label %exit, label %body.ph

body.ph:
  %sub.x = sub nsw i32 8, %xfrac
  %sub.y = sub nsw i32 8, %yfrac
  %cxy = mul nsw i32 %sub.x, %sub.y
  %cXy = mul nsw i32 %xfrac, %sub.y
  %cxY = mul nsw i32 %sub.x, %yfrac
  %cXY = mul nsw i32 %xfrac, %yfrac
  br label %body

body:
  %x = phi i32 [ 0, %body.ph ], [ %inc, %body ]
  %rp = phi ptr [ %r, %body.ph ], [ %rp.next, %body ]
  %op = phi ptr [ %pred_blk, %body.ph ], [ %op.next, %body ]
  %l0 = load i8, ptr %rp, align 1
  %e0 = zext i8 %l0 to i32
  %m0 = mul nsw i32 %cxy, %e0
  %rp1 = getelementptr inbounds nuw i8, ptr %rp, i32 1
  %l1 = load i8, ptr %rp1, align 1
  %e1 = zext i8 %l1 to i32
  %m1 = mul nsw i32 %cXy, %e1
  %rps = getelementptr inbounds nuw i8, ptr %rp, i32 %stride
  %l2 = load i8, ptr %rps, align 1
  %e2 = zext i8 %l2 to i32
  %m2 = mul nsw i32 %cxY, %e2
  %rps1 = getelementptr inbounds nuw i8, ptr %rps, i32 1
  %l3 = load i8, ptr %rps1, align 1
  %e3 = zext i8 %l3 to i32
  %m3 = mul nsw i32 %cXY, %e3
  %a0 = add nsw i32 %m0, %m1
  %a1 = add nsw i32 %m2, %m3
  %a2 = add nsw i32 %a0, 32
  %a3 = add nsw i32 %a2, %a1
  %sh = lshr i32 %a3, 6
  %tr = trunc i32 %sh to i8
  store i8 %tr, ptr %op, align 1
  %inc = add nuw i32 %x, 1
  %rp.next = getelementptr inbounds nuw i8, ptr %rp, i32 1
  %op.next = getelementptr inbounds nuw i8, ptr %op, i32 1
  %done = icmp eq i32 %inc, %w
  br i1 %done, label %exit, label %body

exit:
  ret void
}

; ===========================================================================
; Accept: a naturally aligned i16 add loop.  No widening multiply and no
; misaligned store, so vectorizing really does win and must still happen --
; this change is a correction to specific costs, not a blanket opt-out.
; ===========================================================================

; CHECK-LABEL: @addvec(
; CHECK: <4 x i16>
define void @addvec(ptr noalias %a, ptr noalias %b, i32 %n) {
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %body, label %exit

body:
  %i = phi i32 [ 0, %entry ], [ %inc, %body ]
  %pa = getelementptr inbounds nuw i16, ptr %a, i32 %i
  %pb = getelementptr inbounds nuw i16, ptr %b, i32 %i
  %va = load i16, ptr %pa, align 2
  %vb = load i16, ptr %pb, align 2
  %sum = add i16 %va, %vb
  store i16 %sum, ptr %pa, align 2
  %inc = add nuw nsw i32 %i, 1
  %done = icmp eq i32 %inc, %n
  br i1 %done, label %exit, label %body

exit:
  ret void
}
