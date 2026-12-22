; REQUIRES: asserts
; RUN: opt -passes=vector-combine -debug-only=vector-combine -disable-output -mtriple=x86_64-- -mcpu=x86-64 < %s 2>&1 | FileCheck %s

; Price the insertion into <4 x i8>, not into the candidate load's <16 x i8>.
; CHECK-LABEL: VECTORCOMBINE on avoid_widening_i8_insert
; CHECK: vectorizeLoadInsert: OldCost: 5 vs NewCost: 9
define <4 x i8> @avoid_widening_i8_insert(ptr align 1 dereferenceable(16) %base) {
  %gep = getelementptr inbounds i8, ptr %base, i64 2
  %val = load i8, ptr %gep, align 1
  %res = insertelement <4 x i8> poison, i8 %val, i64 0
  ret <4 x i8> %res
}
