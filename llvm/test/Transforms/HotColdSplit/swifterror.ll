; RUN: opt -passes=hotcoldsplit -hotcoldsplit-threshold=0 -S < %s | FileCheck %s

target datalayout = "e-m:o-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-apple-macosx10.14.0"

%swift_error = type {i64, i8}

declare void @sink() cold
declare swiftcc void @throws(ptr swifterror)

; CHECK-LABEL: define {{.*}}@in_arg(
; CHECK: call void @in_arg.cold.1(ptr swifterror
define void @in_arg(ptr swifterror %error_ptr_ref, i1 %arg) {
  br i1 %arg, label %cold, label %exit

cold:
  store ptr undef, ptr %error_ptr_ref
  call void @sink()
  br label %exit

exit:
  ret void
}

; CHECK-LABEL: define {{.*}}@in_alloca(
; CHECK: call void @in_alloca.cold.1(ptr swifterror
define void @in_alloca(i1 %arg) {
  %err = alloca swifterror ptr
  br i1 %arg, label %cold, label %exit

cold:
  store ptr undef, ptr %err
  call void @sink()
  br label %exit

exit:
  ret void
}

; A function can have only one swifterror parameter, so a cold region that uses
; two swifterror values from outside it is not outlined.
; CHECK-LABEL: define {{.*}}@two_allocas(
; CHECK-NOT: .cold.
; CHECK: call void @sink()
; CHECK: ret void
define void @two_allocas(i1 %arg) {
  %err1 = alloca swifterror ptr
  %err2 = alloca swifterror ptr
  br i1 %arg, label %cold, label %exit

cold:
  call swiftcc void @throws(ptr swifterror %err1)
  call swiftcc void @throws(ptr swifterror %err2)
  call void @sink()
  br label %exit

exit:
  ret void
}

; The same, with an argument and an alloca used in two blocks of the region.
; CHECK-LABEL: define {{.*}}@arg_and_alloca(
; CHECK-NOT: .cold.
; CHECK: call void @sink()
; CHECK: ret void
define void @arg_and_alloca(ptr swifterror %error_ptr_ref, i1 %arg, i1 %arg2) {
  %err = alloca swifterror ptr
  br i1 %arg, label %cold, label %exit

cold:
  store ptr null, ptr %error_ptr_ref
  call void @sink()
  br i1 %arg2, label %cold2, label %exit

cold2:
  store ptr null, ptr %err
  br label %exit

exit:
  ret void
}

; Repeated uses of one swifterror value are one input, and a swifterror
; argument used only outside the region does not count.
; CHECK-LABEL: define {{.*}}@one_input(
; CHECK: call void @one_input.cold.1(ptr swifterror %err)
define void @one_input(ptr swifterror %error_ptr_ref, i1 %arg) {
  %err = alloca swifterror ptr
  store ptr null, ptr %error_ptr_ref
  br i1 %arg, label %cold, label %exit

cold:
  call swiftcc void @throws(ptr swifterror %err)
  call swiftcc void @throws(ptr swifterror %err)
  call void @sink()
  br label %exit

exit:
  ret void
}

; CHECK-LABEL: define {{.*}}@in_arg.cold.1({{.*}} swifterror
; CHECK: call {{.*}}@sink

; CHECK-LABEL: define {{.*}}@in_alloca.cold.1({{.*}} swifterror
; CHECK: call {{.*}}@sink

; CHECK-LABEL: define {{.*}}@one_input.cold.1(ptr swifterror
; CHECK: call swiftcc void @throws(ptr swifterror
; CHECK: call swiftcc void @throws(ptr swifterror
; CHECK: call {{.*}}@sink
