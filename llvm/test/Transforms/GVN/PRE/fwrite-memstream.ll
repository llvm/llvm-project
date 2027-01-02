; RUN: opt -enable-load-pre -enable-scalar-pre -passes='inferattrs,lcssa,gvn' -S < %s | FileCheck %s

@data = external global [1 x i8]

declare i64 @fwrite(ptr, i64, i64, ptr)

; fwrite can reallocate and free the buffer backing an open_memstream stream.
; It therefore must not be inferred as nofree, and GVN must not reload %p after
; the call.
define i8 @test(ptr %p, ptr %stream) {
; CHECK-LABEL: @test(
; CHECK-NEXT:  entry:
; CHECK-NEXT:    br label [[LOOP:%.*]]
; CHECK:       loop:
; CHECK-NEXT:    [[IV:%.*]] = phi i32 [ 0, [[ENTRY:%.*]] ], [ [[IV_NEXT:%.*]], [[BACKEDGE:%.*]] ]
; CHECK-NEXT:    [[X:%.*]] = load i8, ptr [[P:%.*]], align 1
; CHECK-NEXT:    [[COND:%.*]] = icmp eq i32 [[IV]], 7
; CHECK-NEXT:    br i1 [[COND]], label [[COLD:%.*]], label [[BACKEDGE]]
; CHECK:       cold:
; CHECK-NEXT:    [[CALL:%.*]] = call i64 @fwrite(ptr @data, i64 1, i64 1, ptr [[STREAM:%.*]])
; CHECK-NEXT:    br label [[BACKEDGE]]
; CHECK:       backedge:
; CHECK-NEXT:    [[IV_NEXT]] = add i32 [[IV]], 1
; CHECK-NEXT:    [[LOOP_COND:%.*]] = icmp ult i32 [[IV_NEXT]], 8
; CHECK-NEXT:    br i1 [[LOOP_COND]], label [[LOOP]], label [[EXIT:%.*]]
; CHECK:       exit:
; CHECK-NEXT:    ret i8 [[X]]
;
entry:
  br label %loop

loop:
  %iv = phi i32 [ 0, %entry ], [ %iv.next, %backedge ]
  %x = load i8, ptr %p, align 1
  %cond = icmp eq i32 %iv, 7
  br i1 %cond, label %cold, label %backedge

cold:
  %call = call i64 @fwrite(ptr @data, i64 1, i64 1, ptr %stream)
  br label %backedge

backedge:
  %iv.next = add i32 %iv, 1
  %loop.cond = icmp ult i32 %iv.next, 8
  br i1 %loop.cond, label %loop, label %exit

exit:
  ret i8 %x
}
