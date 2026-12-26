; RUN: opt -passes=simplifycfg -S < %s | FileCheck %s

declare void @work()

define void @probe(i1 %a, i1 %b) {
; CHECK-LABEL: @probe(
; CHECK-NEXT:  entry:
; CHECK-NEXT:    [[MERGED:%.*]] = select i1 %a, i1 true, i1 %b
; CHECK-NEXT:    br i1 [[MERGED]], label %exit, label %body
; CHECK-NOT:     call void @llvm.pseudoprobe
; CHECK:         call void @work()
entry:
  br i1 %a, label %exit, label %check

check:
  call void @llvm.pseudoprobe(i64 1, i64 2, i32 0, i64 -1)
  br i1 %b, label %exit, label %body

body:
  call void @work()
  br label %exit

exit:
  ret void
}

define void @probe_with_store(i1 %a, i1 %b, ptr %p) {
; CHECK-LABEL: @probe_with_store(
; CHECK:       br i1 %a, label %exit, label %check
; CHECK:       check:
; CHECK-NEXT:    call void @llvm.pseudoprobe
; CHECK-NEXT:    store volatile i8 1, ptr %p
; CHECK-NEXT:    br i1 %b, label %exit, label %body
entry:
  br i1 %a, label %exit, label %check

check:
  call void @llvm.pseudoprobe(i64 2, i64 2, i32 0, i64 -1)
  store volatile i8 1, ptr %p
  br i1 %b, label %exit, label %body

body:
  call void @work()
  br label %exit

exit:
  ret void
}
