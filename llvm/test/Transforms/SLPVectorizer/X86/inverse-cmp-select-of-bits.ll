; RUN: opt -passes=slp-vectorizer -mtriple=x86_64 -mcpu=x86-64-v3 -verify-each -S < %s | FileCheck %s

; Each true arm contributes its bit under the mixed mask. The reduction chain
; visits those bits out of order.
define i32 @pack_original_mask(<4 x float> %a, <4 x float> %b) {
; CHECK-LABEL: @pack_original_mask(
; CHECK-SAME: <4 x float> [[A:%.*]], <4 x float> [[B:%.*]])
; CHECK-NEXT:    [[CMP:%.*]] = fcmp olt <4 x float> [[A]], [[B]]
; CHECK-NEXT:    [[MIXED:%.*]] = xor <4 x i1> [[CMP]], <i1 false, i1 true, i1 false, i1 true>
; CHECK-NEXT:    [[PACKED:%.*]] = bitcast <4 x i1> [[MIXED]] to i4
; CHECK-NEXT:    [[RES:%.*]] = zext i4 [[PACKED]] to i32
; CHECK-NEXT:    ret i32 [[RES]]
;
  %cmp = fcmp olt <4 x float> %a, %b
  %mixed = xor <4 x i1> %cmp, <i1 false, i1 true, i1 false, i1 true>
  %c0 = extractelement <4 x i1> %mixed, i32 0
  %v0 = select i1 %c0, i32 1, i32 0
  %c1 = extractelement <4 x i1> %mixed, i32 1
  %v1 = select i1 %c1, i32 2, i32 0
  %c2 = extractelement <4 x i1> %mixed, i32 2
  %v2 = select i1 %c2, i32 4, i32 0
  %c3 = extractelement <4 x i1> %mixed, i32 3
  %v3 = select i1 %c3, i32 8, i32 0
  %r1 = or i32 %v2, %v1
  %r2 = or i32 %r1, %v0
  %r3 = or i32 %r2, %v3
  ret i32 %r3
}
