; RUN: opt -aa-pipeline=basic-aa -passes=aa-eval -print-all-alias-modref-info -disable-output < %s 2>&1 | FileCheck %s

target triple = "x86_64-unknown-linux-gnu"

declare double @sqrt(double) memory(errnomem: write)

; The location of a masked load has an upper-bound size. With only lane 0
; enabled, the load accesses 4 bytes, which may be errno.
; CHECK-LABEL: Function: masked_load_upper_bound
; CHECK: Just Mod: %r = call double @sqrt(double %d) <-> %v = call <4 x i32> @llvm.masked.load
; CHECK: Just Ref: %v = call <4 x i32> @llvm.masked.load{{.*}} <-> %r = call double @sqrt(double %d)
define void @masked_load_upper_bound(ptr %p, double %d) {
  %r = call double @sqrt(double %d)
  %v = call <4 x i32> @llvm.masked.load.v4i32.p0(ptr align 4 %p, <4 x i1> <i1 true, i1 false, i1 false, i1 false>, <4 x i32> poison)
  ret void
}

; A precise 16-byte access cannot be errno.
; CHECK-LABEL: Function: load_precise
; CHECK: NoModRef: Ptr: <4 x i32>* %p <-> %r = call double @sqrt(double %d)
define void @load_precise(ptr %p, double %d) {
  %r = call double @sqrt(double %d)
  %v = load <4 x i32>, ptr %p
  ret void
}
