; RUN: not --crash llc < %s -O0 -mtriple=x86_64-unknown-linux-gnu -mattr=+avx512f,+avx512vl 2>&1 | FileCheck %s

; FastISel copies a promoted mask-vector return (v8i1 as v8i16 in xmm0, v1i1 as
; i8 in al) straight into a mask register and crashes in copyPhysReg.

; CHECK: LLVM ERROR: Cannot emit physreg copy instruction

declare <8 x i1> @mask8()
declare <1 x i1> @mask1()
declare void @use8(<8 x i1>)
declare <8 x i32> @llvm.masked.expandload.v8i32.p0(ptr, <8 x i1>, <8 x i32>)
declare i1 @llvm.vector.reduce.or.v1i1(<1 x i1>)

define <8 x i32> @expandload_v8i1(ptr %p) {
  %m = call <8 x i1> @mask8()
  %r = call <8 x i32> @llvm.masked.expandload.v8i32.p0(ptr %p, <8 x i1> %m, <8 x i32> zeroinitializer)
  ret <8 x i32> %r
}

define void @pass_v8i1() {
  %m = call <8 x i1> @mask8()
  call void @use8(<8 x i1> %m)
  ret void
}

define void @reduce_v1i1(ptr %p) {
  %m = call <1 x i1> @mask1()
  %r = call i1 @llvm.vector.reduce.or.v1i1(<1 x i1> %m)
  store i1 %r, ptr %p
  ret void
}
