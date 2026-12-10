; RUN: llvm-as < %s | llvm-dis | FileCheck %s

; Issue: https://github.com/llvm/llvm-project/issues/29043
; PR: https://github.com/llvm/llvm-project/pull/216253
; make sure typed constant vectors still parse fine after the apsint guard

@my_global = external global i32

; CHECK: @g1 = constant <2 x i16> <i16 123, i16 456>
@g1 = constant <2 x i16> <i16 123, i16 456>

; CHECK: @g2 = constant <2 x float> <float 1.000000e+00, float 2.000000e+00>
@g2 = constant <2 x float> <float 1.0, float 2.0>

; CHECK: @g3 = constant <{ i32, i32 }> <{ i32 1, i32 2 }>
@g3 = constant <{ i32, i32 }> <{ i32 1, i32 2 }>

; CHECK: @g4 = constant <2 x ptr> <ptr @my_global, ptr @my_global>
@g4 = constant <2 x ptr> <ptr @my_global, ptr @my_global>

; CHECK: @g7 = constant <4 x i32> splat (i32 7)
@g7 = constant <4 x i32> splat (i32 7)

; A packed struct field may legally be a vector type, so it must not be
; rejected by the constant-vector element checks.
; CHECK: @pk = constant <{ <2 x i16> }> <{ <2 x i16> <i16 1, i16 2> }>
@pk = constant <{ <2 x i16> }> <{ <2 x i16> <i16 1, i16 2> }>

; An array may legally contain vector-typed elements as well.
; CHECK: @arr = constant [2 x <2 x i16>] [<2 x i16> <i16 1, i16 2>, <2 x i16> <i16 3, i16 4>]
@arr = constant [2 x <2 x i16>] [<2 x i16> <i16 1, i16 2>, <2 x i16> <i16 3, i16 4>]
