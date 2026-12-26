; RUN: llc -O1 -mtriple=x86_64-- -stop-after=machine-sink -o - %s | FileCheck %s

; A write to the stack pointer deallocates the stack memory below it, so a
; dynamic alloca made afterwards may reuse that storage. MachineSink must not
; move a load across such a write, even though nothing in between aliases the
; load: alias analysis only proves the two objects are distinct while both are
; live.

; Here the llvm.stackrestore and the second alloca are in the same block as the
; load, after it.  Without the fix the load is sunk out of the block and reads
; memory that %b.sb has taken over.

define i32 @same_block(i32 %n, i1 %c, i1 %c2, i32 %m) {
; CHECK-LABEL: name: same_block
; CHECK-LABEL: bb.0.entry.sb:
; CHECK:         MOV32rm
; CHECK:         $rsp = COPY
; CHECK-LABEL: bb.1.mid.sb:
; CHECK-NOT:     MOV32rm
; CHECK-LABEL: bb.{{[0-9]+}}.tail.sb:
; CHECK-NOT:     MOV32rm
; CHECK-LABEL: bb.{{[0-9]+}}.skip.sb:
; CHECK-NOT:     MOV32rm
; CHECK-LABEL: bb.{{[0-9]+}}.end.sb:
; CHECK-NOT:     MOV32rm
entry.sb:
  %sp = call ptr @llvm.stacksave.p0()
  %a = alloca i32, i32 %n, align 16
  %ga = getelementptr i32, ptr %a, i32 %m
  %v = load i32, ptr %ga, align 4
  call void @llvm.stackrestore.p0(ptr %sp)
  %b = alloca i32, i32 %n, align 16
  %gb = getelementptr i32, ptr %b, i32 %m
  br i1 %c, label %mid.sb, label %tail.sb

mid.sb:
  store i32 7, ptr %gb, align 4
  br label %tail.sb

tail.sb:
  %q = phi i32 [ 0, %entry.sb ], [ 1, %mid.sb ]
  br i1 %c2, label %skip.sb, label %end.sb

skip.sb:
  br label %end.sb

end.sb:
  %p = phi i32 [ %v, %tail.sb ], [ 0, %skip.sb ]
  %r = add i32 %p, %q
  ret i32 %r
}

; The same thing with the llvm.stackrestore and the second alloca in a block
; between the load and the block it would be sunk to.  Without the fix
; hasStoreBetween() reports no aliasing store in %mid.ob and the load is sunk
; past it.

define i32 @other_block(i32 %n, i1 %c, i1 %c2, i32 %m) {
; CHECK-LABEL: name: other_block
; CHECK-LABEL: bb.0.entry.ob:
; CHECK:         MOV32rm
; CHECK-LABEL: bb.1.mid.ob:
; CHECK-NOT:     MOV32rm
; CHECK-LABEL: bb.{{[0-9]+}}.tail.ob:
; CHECK-NOT:     MOV32rm
; CHECK-LABEL: bb.{{[0-9]+}}.skip.ob:
; CHECK-NOT:     MOV32rm
; CHECK-LABEL: bb.{{[0-9]+}}.end.ob:
; CHECK-NOT:     MOV32rm
entry.ob:
  %sp = call ptr @llvm.stacksave.p0()
  %a = alloca i32, i32 %n, align 16
  %ga = getelementptr i32, ptr %a, i32 %m
  %v = load i32, ptr %ga, align 4
  br i1 %c, label %mid.ob, label %tail.ob

mid.ob:
  call void @llvm.stackrestore.p0(ptr %sp)
  %b = alloca i32, i32 %n, align 16
  %gb = getelementptr i32, ptr %b, i32 %m
  store i32 7, ptr %gb, align 4
  br label %tail.ob

tail.ob:
  %q = phi i32 [ 0, %entry.ob ], [ 1, %mid.ob ]
  br i1 %c2, label %skip.ob, label %end.ob

skip.ob:
  br label %end.ob

end.ob:
  %p = phi i32 [ %v, %tail.ob ], [ 0, %skip.ob ]
  %r = add i32 %p, %q
  ret i32 %r
}

declare ptr @llvm.stacksave.p0()
declare void @llvm.stackrestore.p0(ptr)
