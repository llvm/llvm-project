; RUN: opt < %s -passes='simplifycfg<hoist-common-insts>' -S | FileCheck %s

declare i32 @llvm.smax.i32(i32, i32)

define i32 @hoist_commuted_smax_noundef(i1 %c, i32 %a, i32 %b) {
; CHECK-LABEL: define i32 @hoist_commuted_smax_noundef(
; CHECK-SAME:    i1 %c, i32 %a, i32 %b) {
; CHECK:         %[[R:[a-zA-Z0-9_.]+]] = call i32 @llvm.smax.i32(i32 %a, i32 %b)
; CHECK-NOT:     noundef
; CHECK:         ret i32 %[[R]]
entry:
  br i1 %c, label %then, label %else

then:
  %r1 = call i32 @llvm.smax.i32(i32 noundef %a, i32 %b)
  ret i32 %r1

else:
  %r2 = call i32 @llvm.smax.i32(i32 noundef %b, i32 %a)
  ret i32 %r2
}
