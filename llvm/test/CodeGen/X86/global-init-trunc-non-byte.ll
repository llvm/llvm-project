; RUN: not llc < %s -mtriple=x86_64-linux-gnu 2>&1 | FileCheck %s

; A trunc in a global initializer is emitted as the operand expression and
; the assembler truncates it to the emitted size, the alloc size of the type.
; When the alloc size is wider than the type (i1, i7, i24, i40) that would
; leave the bits above the type's width set, so it is reported as unsupported.

@a = global [130 x i8] zeroinitializer
@b = global [2 x i8] zeroinitializer

; CHECK: error: unsupported expression in static initializer: trunc (i64 sub (i64 ptrtoint (ptr @b to i64), i64 ptrtoint (ptr @a to i64)) to i1)
@g1 = global i1 trunc (i64 sub (i64 ptrtoint (ptr @b to i64), i64 ptrtoint (ptr @a to i64)) to i1)

; CHECK: error: unsupported expression in static initializer: trunc (i64 sub (i64 ptrtoint (ptr @b to i64), i64 ptrtoint (ptr @a to i64)) to i7)
@g7 = global i7 trunc (i64 sub (i64 ptrtoint (ptr @b to i64), i64 ptrtoint (ptr @a to i64)) to i7)

; CHECK: error: unsupported expression in static initializer: trunc (i64 sub (i64 ptrtoint (ptr @b to i64), i64 ptrtoint (ptr @a to i64)) to i24)
@g24 = global i24 trunc (i64 sub (i64 ptrtoint (ptr @b to i64), i64 ptrtoint (ptr @a to i64)) to i24)

; CHECK: error: unsupported expression in static initializer: trunc (i64 sub (i64 ptrtoint (ptr @b to i64), i64 ptrtoint (ptr @a to i64)) to i40)
@g40 = global i40 trunc (i64 sub (i64 ptrtoint (ptr @b to i64), i64 ptrtoint (ptr @a to i64)) to i40)

; A trunc to a type whose alloc size equals its width is still emitted.
; CHECK-NOT: error: {{.*}} to i32)
@g32 = global i32 trunc (i64 sub (i64 ptrtoint (ptr @b to i64), i64 ptrtoint (ptr @a to i64)) to i32)
