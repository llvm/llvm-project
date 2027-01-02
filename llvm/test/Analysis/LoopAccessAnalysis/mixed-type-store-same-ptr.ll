; RUN: opt -passes='print<access-info>' -disable-output < %s 2>&1 | FileCheck %s

define void @wide_store_hidden_by_same_type_store(ptr %p, i64 %k, i64 %n) {
; CHECK-LABEL: 'wide_store_hidden_by_same_type_store'
; CHECK:         Report: unsafe dependent memory operations in loop
; CHECK:         IndirectUnsafe:
; CHECK-NEXT:        %x = load i32, ptr %arrayidx, align 4 ->
; CHECK-NEXT:        store i64 %add, ptr %arrayidx, align 4
;
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %arrayidx = getelementptr inbounds i32, ptr %p, i64 %i
  %x = load i32, ptr %arrayidx, align 4
  %conv = zext i32 %x to i64
  %add = add i64 %k, %conv
  store i64 %add, ptr %arrayidx, align 4
  %incx = add i32 %x, 1
  store i32 %incx, ptr %arrayidx, align 4
  %inc = add nuw nsw i64 %i, 1
  %exit = icmp eq i64 %inc, %n
  br i1 %exit, label %exit.bb, label %loop

exit.bb:
  ret void
}

define void @same_type_read_modify_write(ptr %p, i64 %n) {
; CHECK-LABEL: 'same_type_read_modify_write'
; CHECK:         Memory dependences are safe
; CHECK-NEXT:    Dependences:
; CHECK-NEXT:    Run-time memory checks:
;
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %arrayidx = getelementptr inbounds i32, ptr %p, i64 %i
  %x = load i32, ptr %arrayidx, align 4
  %incx = add i32 %x, 1
  store i32 %incx, ptr %arrayidx, align 4
  %inc = add nuw nsw i64 %i, 1
  %exit = icmp eq i64 %inc, %n
  br i1 %exit, label %exit.bb, label %loop

exit.bb:
  ret void
}
