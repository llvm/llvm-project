; RUN: not llvm-as -disable-output < %s 2>&1 | FileCheck %s

define <4 x i32> @war_not_i1(i64 %a, i64 %b) {
; CHECK:      loop_dependence_mask: element type is not i1
; CHECK-NEXT: %res = call <4 x i32> @llvm.loop.dependence.war.mask.v4i32.i64(i64 %a, i64 %b, i64 4)
  %res = call <4 x i32> @llvm.loop.dependence.war.mask.v4i32.i64(i64 %a, i64 %b, i64 4)
  ret <4 x i32> %res
}

define <4 x i32> @raw_not_i1(i64 %a, i64 %b) {
; CHECK:      loop_dependence_mask: element type is not i1
; CHECK-NEXT: %res = call <4 x i32> @llvm.loop.dependence.raw.mask.v4i32.i64(i64 %a, i64 %b, i64 4)
  %res = call <4 x i32> @llvm.loop.dependence.raw.mask.v4i32.i64(i64 %a, i64 %b, i64 4)
  ret <4 x i32> %res
}
