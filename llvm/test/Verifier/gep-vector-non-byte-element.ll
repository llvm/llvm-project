; RUN: split-file %s %t
; RUN: not llvm-as < %t/const-expr.ll 2>&1 | FileCheck %t/const-expr.ll
; RUN: not llvm-as < %t/instruction.ll 2>&1 | FileCheck %t/instruction.ll

; This testcase is invalid because we are indexing into a vector
; with non-byte-addressable element type (i1).

;--- const-expr.ll
; CHECK: getelementptr into vector with non-byte-addressable element type
@x = global i8 0
@p = global ptr getelementptr (<2 x i1>, ptr @x, i64 0, i64 1)

;--- instruction.ll
; CHECK: getelementptr into vector with non-byte-addressable element type
define ptr @test(ptr %p) {
  %gep = getelementptr <2 x i1>, ptr %p, i64 0, i64 1
  ret ptr %gep
}
