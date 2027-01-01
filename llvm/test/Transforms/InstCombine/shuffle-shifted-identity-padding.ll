; RUN: opt < %s -passes=instcombine -S | FileCheck %s

; Fold concat of two shifted identity-with-padding shuffles (as emitted by
; SROA::insertVector when widening upper and lower halves into a wider vector).
define <8 x i8> @concat_shifted_identity_padding(<4 x i8> %a, <4 x i8> %b) {
; CHECK-LABEL: define <8 x i8> @concat_shifted_identity_padding(
; CHECK-SAME: <4 x i8> [[A:%.*]], <4 x i8> [[B:%.*]]) {
; CHECK-NEXT:    [[CAT:%.*]] = shufflevector <4 x i8> [[A]], <4 x i8> [[B]], <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
; CHECK-NEXT:    ret <8 x i8> [[CAT]]
;
  %lo = shufflevector <4 x i8> %a, <4 x i8> poison, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 poison, i32 poison, i32 poison, i32 poison>
  %hi = shufflevector <4 x i8> %b, <4 x i8> poison, <8 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 0, i32 1, i32 2, i32 3>
  %cat = shufflevector <8 x i8> %lo, <8 x i8> %hi, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 12, i32 13, i32 14, i32 15>
  ret <8 x i8> %cat
}

; Selecting padding from the shifted RHS must not turn poison into %a[3].
define <8 x i8> @select_shifted_padding(<4 x i8> %a, <4 x i8> %b) {
; CHECK-LABEL: @select_shifted_padding(
; CHECK-NEXT:    [[RES:%.*]] = shufflevector <4 x i8> %a, <4 x i8> %b, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 poison, i32 6, i32 7>
; CHECK-NEXT:    ret <8 x i8> [[RES]]
;
  %lo = shufflevector <4 x i8> %a, <4 x i8> poison, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 poison, i32 poison, i32 poison, i32 poison>
  %hi = shufflevector <4 x i8> %b, <4 x i8> poison, <8 x i32> <i32 poison, i32 poison, i32 0, i32 1, i32 2, i32 3, i32 poison, i32 poison>
  %res = shufflevector <8 x i8> %lo, <8 x i8> %hi, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 10, i32 8, i32 12, i32 13>
  ret <8 x i8> %res
}

; End-to-end 2-stage deinterleave butterfly using SROA's wide concat pattern
; (leading/trailing poison widening across stages): each wide concat + even/odd
; deinterleave collapses into direct narrow 2-input shufflevectors while
; preserving the 2-stage butterfly.
define void @deinterleave_butterfly_shifted_padding(<4 x i8> %in0, <4 x i8> %in1, <4 x i8> %in2, <4 x i8> %in3, ptr %out) {
; CHECK-LABEL: define void @deinterleave_butterfly_shifted_padding(
; CHECK-SAME: <4 x i8> [[IN0:%.*]], <4 x i8> [[IN1:%.*]], <4 x i8> [[IN2:%.*]], <4 x i8> [[IN3:%.*]], ptr [[OUT:%.*]]) {
; CHECK-NEXT:    [[D01_E:%.*]] = shufflevector <4 x i8> [[IN0]], <4 x i8> [[IN1]], <4 x i32> <i32 0, i32 2, i32 4, i32 6>
; CHECK-NEXT:    [[D01_O:%.*]] = shufflevector <4 x i8> [[IN0]], <4 x i8> [[IN1]], <4 x i32> <i32 1, i32 3, i32 5, i32 7>
; CHECK-NEXT:    [[D23_E:%.*]] = shufflevector <4 x i8> [[IN2]], <4 x i8> [[IN3]], <4 x i32> <i32 0, i32 2, i32 4, i32 6>
; CHECK-NEXT:    [[D23_O:%.*]] = shufflevector <4 x i8> [[IN2]], <4 x i8> [[IN3]], <4 x i32> <i32 1, i32 3, i32 5, i32 7>
; CHECK-NEXT:    [[OUT0:%.*]] = shufflevector <4 x i8> [[D01_E]], <4 x i8> [[D23_E]], <4 x i32> <i32 0, i32 2, i32 4, i32 6>
; CHECK-NEXT:    [[OUT2:%.*]] = shufflevector <4 x i8> [[D01_E]], <4 x i8> [[D23_E]], <4 x i32> <i32 1, i32 3, i32 5, i32 7>
; CHECK-NEXT:    [[OUT1:%.*]] = shufflevector <4 x i8> [[D01_O]], <4 x i8> [[D23_O]], <4 x i32> <i32 0, i32 2, i32 4, i32 6>
; CHECK-NEXT:    [[OUT3:%.*]] = shufflevector <4 x i8> [[D01_O]], <4 x i8> [[D23_O]], <4 x i32> <i32 1, i32 3, i32 5, i32 7>
; CHECK-NEXT:    store <4 x i8> [[OUT0]], ptr [[OUT]], align 4
; CHECK-NEXT:    [[Q1:%.*]] = getelementptr inbounds nuw i8, ptr [[OUT]], i64 4
; CHECK-NEXT:    store <4 x i8> [[OUT1]], ptr [[Q1]], align 4
; CHECK-NEXT:    [[Q2:%.*]] = getelementptr inbounds nuw i8, ptr [[OUT]], i64 8
; CHECK-NEXT:    store <4 x i8> [[OUT2]], ptr [[Q2]], align 4
; CHECK-NEXT:    [[Q3:%.*]] = getelementptr inbounds nuw i8, ptr [[OUT]], i64 12
; CHECK-NEXT:    store <4 x i8> [[OUT3]], ptr [[Q3]], align 4
; CHECK-NEXT:    ret void
;
  %lo0 = shufflevector <4 x i8> %in0, <4 x i8> poison, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 poison, i32 poison, i32 poison, i32 poison>
  %hi0 = shufflevector <4 x i8> %in1, <4 x i8> poison, <8 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 0, i32 1, i32 2, i32 3>
  %cat0 = shufflevector <8 x i8> %lo0, <8 x i8> %hi0, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 12, i32 13, i32 14, i32 15>
  %d01_e = shufflevector <8 x i8> %cat0, <8 x i8> poison, <4 x i32> <i32 0, i32 2, i32 4, i32 6>
  %d01_o = shufflevector <8 x i8> %cat0, <8 x i8> poison, <4 x i32> <i32 1, i32 3, i32 5, i32 7>

  %lo1 = shufflevector <4 x i8> %in2, <4 x i8> poison, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 poison, i32 poison, i32 poison, i32 poison>
  %hi1 = shufflevector <4 x i8> %in3, <4 x i8> poison, <8 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 0, i32 1, i32 2, i32 3>
  %cat1 = shufflevector <8 x i8> %lo1, <8 x i8> %hi1, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 12, i32 13, i32 14, i32 15>
  %d23_e = shufflevector <8 x i8> %cat1, <8 x i8> poison, <4 x i32> <i32 0, i32 2, i32 4, i32 6>
  %d23_o = shufflevector <8 x i8> %cat1, <8 x i8> poison, <4 x i32> <i32 1, i32 3, i32 5, i32 7>

  %lo2 = shufflevector <4 x i8> %d01_e, <4 x i8> poison, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 poison, i32 poison, i32 poison, i32 poison>
  %hi2 = shufflevector <4 x i8> %d23_e, <4 x i8> poison, <8 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 0, i32 1, i32 2, i32 3>
  %cat2 = shufflevector <8 x i8> %lo2, <8 x i8> %hi2, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 12, i32 13, i32 14, i32 15>
  %out0 = shufflevector <8 x i8> %cat2, <8 x i8> poison, <4 x i32> <i32 0, i32 2, i32 4, i32 6>
  %out2 = shufflevector <8 x i8> %cat2, <8 x i8> poison, <4 x i32> <i32 1, i32 3, i32 5, i32 7>

  %lo3 = shufflevector <4 x i8> %d01_o, <4 x i8> poison, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 poison, i32 poison, i32 poison, i32 poison>
  %hi3 = shufflevector <4 x i8> %d23_o, <4 x i8> poison, <8 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 0, i32 1, i32 2, i32 3>
  %cat3 = shufflevector <8 x i8> %lo3, <8 x i8> %hi3, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 12, i32 13, i32 14, i32 15>
  %out1 = shufflevector <8 x i8> %cat3, <8 x i8> poison, <4 x i32> <i32 0, i32 2, i32 4, i32 6>
  %out3 = shufflevector <8 x i8> %cat3, <8 x i8> poison, <4 x i32> <i32 1, i32 3, i32 5, i32 7>

  store <4 x i8> %out0, ptr %out, align 4
  %q1 = getelementptr inbounds nuw i8, ptr %out, i64 4
  store <4 x i8> %out1, ptr %q1, align 4
  %q2 = getelementptr inbounds nuw i8, ptr %out, i64 8
  store <4 x i8> %out2, ptr %q2, align 4
  %q3 = getelementptr inbounds nuw i8, ptr %out, i64 12
  store <4 x i8> %out3, ptr %q3, align 4
  ret void
}

; Negative test: non-identity permutation in widened operand must not fold.
define <8 x i8> @negative_non_identity_shifted(<4 x i8> %a, <4 x i8> %b) {
; CHECK-LABEL: define <8 x i8> @negative_non_identity_shifted(
; CHECK-SAME: <4 x i8> [[A:%.*]], <4 x i8> [[B:%.*]]) {
; CHECK-NEXT:    [[LO:%.*]] = shufflevector <4 x i8> [[A]], <4 x i8> poison, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 poison, i32 poison, i32 poison, i32 poison>
; CHECK-NEXT:    [[HI:%.*]] = shufflevector <4 x i8> [[B]], <4 x i8> poison, <8 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 3, i32 2, i32 1, i32 0>
; CHECK-NEXT:    [[CAT:%.*]] = shufflevector <8 x i8> [[LO]], <8 x i8> [[HI]], <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 12, i32 13, i32 14, i32 15>
; CHECK-NEXT:    ret <8 x i8> [[CAT]]
;
  %lo = shufflevector <4 x i8> %a, <4 x i8> poison, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 poison, i32 poison, i32 poison, i32 poison>
  %hi = shufflevector <4 x i8> %b, <4 x i8> poison, <8 x i32> <i32 poison, i32 poison, i32 poison, i32 poison, i32 3, i32 2, i32 1, i32 0>
  %cat = shufflevector <8 x i8> %lo, <8 x i8> %hi, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 12, i32 13, i32 14, i32 15>
  ret <8 x i8> %cat
}
