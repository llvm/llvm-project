; RUN: split-file %s %t
; RUN: not llvm-as -disable-output %t/base-not-ptr.ll 2>&1 | FileCheck %t/base-not-ptr.ll
; RUN: not llvm-as -disable-output %t/missing-comma.ll 2>&1 | FileCheck %t/missing-comma.ll
; RUN: not llvm-as -disable-output %t/signed-scale.ll 2>&1 | FileCheck %t/signed-scale.ll
; RUN: not llvm-as -disable-output %t/scale-exceeds-index-size.ll 2>&1 | FileCheck %t/scale-exceeds-index-size.ll
; RUN: not llvm-as -disable-output %t/scale-too-large.ll 2>&1 | FileCheck %t/scale-too-large.ll
; RUN: not llvm-as -disable-output %t/missing-star.ll 2>&1 | FileCheck %t/missing-star.ll
; RUN: not llvm-as -disable-output %t/offset-not-int.ll 2>&1 | FileCheck %t/offset-not-int.ll
; RUN: not llvm-as -disable-output %t/offset-wrong-size.ll 2>&1 | FileCheck %t/offset-wrong-size.ll
; RUN: not llvm-as -disable-output %t/offset-wrong-vector.ll 2>&1 | FileCheck %t/offset-wrong-vector.ll
; RUN: not llvm-as -disable-output %t/too-many-operands.ll 2>&1 | FileCheck %t/too-many-operands.ll
; RUN: not llvm-as -disable-output %t/constexpr-base-not-ptr.ll 2>&1 | FileCheck %t/constexpr-base-not-ptr.ll
; RUN: not llvm-as -disable-output %t/constexpr-no-scale.ll 2>&1 | FileCheck %t/constexpr-no-scale.ll
; RUN: not llvm-as -disable-output %t/constexpr-offset-not-int.ll 2>&1 | FileCheck %t/constexpr-offset-not-int.ll
; RUN: not llvm-as -disable-output %t/constexpr-too-many-operands.ll 2>&1 | FileCheck %t/constexpr-too-many-operands.ll
; RUN: not llvm-as -disable-output %t/constexpr-offset-wrong-size.ll 2>&1 | FileCheck %t/constexpr-offset-wrong-size.ll

;--- base-not-ptr.ll
; CHECK: ptradd base must be a pointer
define void @test(i64 %p, i64 %idx) {
  ptradd i64 %p, i64 %idx
  ret void
}

;--- missing-comma.ll
; CHECK: expected comma after ptradd base pointer
define void @test(ptr %p, i64 %idx) {
  ptradd ptr %p i64 %idx
  ret void
}

;--- signed-scale.ll
; CHECK: expected unsigned integer scale
define void @test(ptr %p, i64 %idx) {
  ptradd ptr %p, -1 * i64 %idx
  ret void
}

;--- scale-exceeds-index-size.ll
; CHECK: ptradd scale exceeds index type size
define void @test(ptr %p, i64 %idx) {
  ptradd ptr %p, u0x10000000000000000 * i64 %idx
  ret void
}

;--- scale-too-large.ll
target datalayout = "p:128:128"
; CHECK: ptradd scale larger than 64 bits is currently not supported
define void @test(ptr %p, i64 %idx) {
  ptradd ptr %p, u0x10000000000000000 * i64 %idx
  ret void
}

;--- missing-star.ll
; CHECK: expected '*' after ptradd scale
define void @test(ptr %p, i64 %idx) {
  ptradd ptr %p, 4 i64 %idx
  ret void
}

;--- offset-not-int.ll
; CHECK: ptradd offset must be an integer
define void @test(ptr %p, ptr %idx) {
  ptradd ptr %p, ptr %idx
  ret void
}

;--- offset-wrong-size.ll
; CHECK: ptradd offset must have width of index type (i64)
define void @test(ptr %p, i32 %idx) {
  ptradd ptr %p, i32 %idx
  ret void
}

;--- offset-wrong-vector.ll
; CHECK: ptradd vector offset has wrong number of elements
define void @test(<2 x ptr> %p, <3 x i64> %idx) {
  ptradd <2 x ptr> %p, <3 x i64> %idx
  ret void
}

;--- too-many-operands.ll
; CHECK: expected metadata after comma
define void @test(ptr %p, i64 %idx) {
  ptradd ptr %p, i64 %idx, i64 1
  ret void
}

;--- constexpr-base-not-ptr.ll
; CHECK: base of ptradd must be a pointer
@g1 = external global i8
@g2 = global ptr ptradd (i64 ptrtoint (ptr @g1 to i64), i64 1)

;--- constexpr-no-scale.ll
; CHECK: expected type
@g1 = external global i8
@g2 = global ptr ptradd (ptr @g1, 4 * i64 ptrtoint (ptr @g1 to i64))

;--- constexpr-offset-not-int.ll
; CHECK: ptradd index must be an integer
@g1 = external global i8
@g2 = global ptr ptradd (ptr @g1, ptr @g1)

;--- constexpr-too-many-operands.ll
; CHECK: ptradd must have one offset operand
@g1 = external global i8
@g2 = global ptr ptradd (ptr @g1, i64 1, i64 2)

;--- constexpr-offset-wrong-size.ll
; CHECK: ptradd offset must have width of index type (i64)
@g1 = external global i8
@g2 = global ptr ptradd (ptr @g1, i32 1)
