; RUN: opt < %s -passes=gvn-hoist -S | FileCheck %s

define void @hoist_store_gep_flags(i1 %c, ptr %slot, ptr %p, i64 %off) {
; CHECK-LABEL: define void @hoist_store_gep_flags(
; CHECK-SAME:    i1 %c, ptr %slot, ptr %p, i64 %off) {
; CHECK:       entry:
; CHECK-NEXT:    %[[DST:[a-zA-Z0-9_.]+]] = getelementptr inbounds nuw i8, ptr %slot, i64 0
; CHECK-NEXT:    %[[VAL:[a-zA-Z0-9_.]+]] = getelementptr i8, ptr %p, i64 %off
; CHECK-NEXT:    store ptr %[[VAL]], ptr %[[DST]], align 8
; CHECK-NEXT:    br i1 %c, label %if.then, label %if.else
entry:
  br i1 %c, label %if.then, label %if.else

if.then:
  %dst1 = getelementptr inbounds nuw i8, ptr %slot, i64 0
  %val1 = getelementptr inbounds nuw i8, ptr %p, i64 %off
  store ptr %val1, ptr %dst1, align 8
  br label %exit

if.else:
  %dst2 = getelementptr inbounds nuw i8, ptr %slot, i64 0
  %val2 = getelementptr i8, ptr %p, i64 %off
  store ptr %val2, ptr %dst2, align 8
  br label %exit

exit:
  ret void
}
