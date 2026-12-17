; RUN: opt -S -passes=openmp-opt < %s | FileCheck %s
; RUN: opt -S -passes=openmp-opt,always-inline -openmp-opt-inline-device < %s \
; RUN:   | FileCheck %s --check-prefix=INL
; RUN: sed 's/"openmp-device"/"openmp-host"/' %s \
; RUN:   | opt -S -passes=openmp-opt | FileCheck %s --check-prefix=HOST

; Calls whose type does not match the function they call are made properly
; typed by OpenMPOpt on device modules, so that the callee can be inlined.

target triple = "amdgcn-amd-amdhsa"

@G = external global i32
@GF = external global float

; Callees with a body.
define internal void @body_f(float %f) {
  %i = fptosi float %f to i32
  store i32 %i, ptr @G, align 4
  ret void
}

define internal float @ret_f() {
  %v = load float, ptr @GF, align 4
  ret float %v
}

define internal void @body_one(i32 %a) {
  store i32 %a, ptr @G, align 4
  ret void
}

; Callee without a body.
declare void @ext_f(float)

; Argument type differs (i32 passed, float expected).
define void @caller_arg(i32 %x) {
; CHECK-LABEL: define void @caller_arg(
; CHECK:         bitcast i32 %x to float
; CHECK-NEXT:    call void @body_f(float
; INL-LABEL: define void @caller_arg(
; INL-NOT:     call
; INL:         ret void
; HOST-LABEL: define void @caller_arg(
; HOST:         call void @body_f(i32 %x)
  call void (i32) @body_f(i32 %x)
  ret void
}

; Return type differs (i32 expected by the call, float returned).
define void @caller_ret() {
; CHECK-LABEL: define void @caller_ret(
; CHECK:         call float @ret_f()
; CHECK-NEXT:    bitcast float %{{.*}} to i32
; HOST-LABEL: define void @caller_ret(
; HOST:         call i32 @ret_f()
  %r = call i32 () @ret_f()
  store i32 %r, ptr @G, align 4
  ret void
}

; The callee has no body, so the call is left alone.
define void @caller_decl(i32 %x) {
; CHECK-LABEL: define void @caller_decl(
; CHECK:         call void @ext_f(i32 %x)
  call void (i32) @ext_f(i32 %x)
  ret void
}

; More arguments than the callee takes: not fixable, left alone.
define void @caller_too_many(i32 %x) {
; CHECK-LABEL: define void @caller_too_many(
; CHECK:         call void @body_one(i32 %x, i32 %x)
  call void (i32, i32) @body_one(i32 %x, i32 %x)
  ret void
}

; Fewer arguments than the callee takes: left alone.
define void @caller_too_few() {
; CHECK-LABEL: define void @caller_too_few(
; CHECK:         call void @body_one()
  call void () @body_one()
  ret void
}

define internal i32 @ret_int() {
  %v = load i32, ptr @G, align 4
  ret i32 %v
}

; A call that must be a tail call is left alone, since a conversion after it
; would break the tail call.
define float @caller_musttail() {
; CHECK-LABEL: define float @caller_musttail(
; CHECK:         musttail call float @ret_int()
; CHECK-NEXT:    ret float
  %r = musttail call float () @ret_int()
  ret float %r
}

!llvm.module.flags = !{!0, !1}

!0 = !{i32 7, !"openmp", i32 51}
!1 = !{i32 7, !"openmp-device", i32 51}
