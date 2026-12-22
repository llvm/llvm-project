; RUN: opt -mtriple=hexagon -mcpu=hexagonv73 --enable-hexagon-scalar-vectorization \
; RUN:     -passes=loop-vectorize -S < %s | FileCheck %s --check-prefix=VEC
; RUN: opt -mtriple=hexagon -mcpu=hexagonv73 --enable-hexagon-scalar-vectorization \
; RUN:     -passes=loop-vectorize < %s \
; RUN:   | llc -mtriple=hexagon -mcpu=hexagonv73 -o - | FileCheck %s --check-prefix=ASM

; A conditional scalar assignment -- "if (a[i] >= b[i]) x = a[i];" -- is
; vectorized on the scalar-SIMD path as a <VF x i1> "any active lane" mask
; carried in a phi, combined with a scalar-condition select over that mask.
; That select has a vNi1 result, which used to hit the vector-of-i32 promotion
; in HexagonTargetLowering and assert in the vector legalizer.  Check that the
; mask select is still formed, and that it now reaches the assembler.

; VEC-LABEL: @csa(
; VEC: vector.body:
; VEC: phi <2 x i1>
; VEC: select i1 %{{.*}}, <2 x i1> %{{.*}}, <2 x i1> %{{.*}}

; ASM-LABEL: csa:
; ASM: vcmpw.gt
; ASM: :endloop0

define i32 @csa(ptr noalias %a, ptr noalias %b, i32 %n) {
entry:
  %cmp = icmp sgt i32 %n, 0
  br i1 %cmp, label %loop, label %exit

loop:
  %iv = phi i32 [ 0, %entry ], [ %iv.next, %loop ]
  %rdx = phi i32 [ 1, %entry ], [ %sel, %loop ]
  %gep.a = getelementptr inbounds i32, ptr %a, i32 %iv
  %load.a = load i32, ptr %gep.a, align 4
  %gep.b = getelementptr inbounds i32, ptr %b, i32 %iv
  %load.b = load i32, ptr %gep.b, align 4
  %c = icmp slt i32 %load.a, %load.b
  %sel = select i1 %c, i32 %rdx, i32 %load.a
  %iv.next = add nuw nsw i32 %iv, 1
  %done = icmp eq i32 %iv.next, %n
  br i1 %done, label %exit, label %loop

exit:
  %res = phi i32 [ 1, %entry ], [ %sel, %loop ]
  ret i32 %res
}
