; RUN: not opt -passes=verify < %s 2>&1 | FileCheck %s

; In this data layout the store size of i24 is 3 and its allocation size 4,
; and i16 is 4-byte aligned, so its store size is 2 and its allocation size 4.

target datalayout = "e-i16:32"

; CHECK: memset pattern type must have equal store and allocation sizes
; CHECK-NEXT: call void @llvm.experimental.memset.pattern.p0.i24.i64(
define void @i24(ptr %p) {
  call void @llvm.experimental.memset.pattern.p0.i24.i64(ptr %p, i24 0, i64 4, i1 false)
  ret void
}

; CHECK: memset pattern type must have equal store and allocation sizes
; CHECK-NEXT: call void @llvm.experimental.memset.pattern.p0.i16.i64(
define void @i16(ptr %p) {
  call void @llvm.experimental.memset.pattern.p0.i16.i64(ptr %p, i16 0, i64 4, i1 false)
  ret void
}

; CHECK-NOT: memset pattern type
define void @i32(ptr %p) {
  call void @llvm.experimental.memset.pattern.p0.i32.i64(ptr %p, i32 0, i64 4, i1 false)
  ret void
}

; CHECK: zero-sized types cannot be used as memset patterns
; CHECK-NEXT: call void @llvm.experimental.memset.pattern.p0.sl_s.i64(
define void @empty_struct(ptr %p, i64 %n) {
  call void @llvm.experimental.memset.pattern(ptr %p, {} zeroinitializer, i64 %n, i1 false)
  ret void
}

; CHECK: zero-sized types cannot be used as memset patterns
; CHECK-NEXT: call void @llvm.experimental.memset.pattern.p0.a0i8.i64(
define void @zero_array(ptr %p, i64 %n) {
  call void @llvm.experimental.memset.pattern(ptr %p, [0 x i8] zeroinitializer, i64 %n, i1 false)
  ret void
}

; CHECK: zero-sized types cannot be used as memset patterns
; CHECK-NEXT: call void @llvm.experimental.memset.pattern.p0.sl_sl_sa0i8s.i64(
define void @nested_empty(ptr %p, i64 %n) {
  call void @llvm.experimental.memset.pattern(ptr %p, { {}, [0 x i8] } zeroinitializer, i64 %n, i1 false)
  ret void
}
