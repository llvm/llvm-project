; A call to a function that pops its own stack arguments leaves SP higher by
; the popped amount until the caller puts it back. With a reserved call frame
; that adjustment must come straight after the call: the register allocators
; (fast and greedy) may place a spill or a reload between the call and the
; call frame destroy, and its frame index is resolved against the reserved SP.
; FastISel gave the call frame destroy no callee pop amount at all, so SP was
; never put back; it now leaves these calls to SelectionDAG.
;
; RUN: llc -mtriple=arm64-apple-macosx -O0 < %s | FileCheck %s
; RUN: llc -mtriple=arm64-apple-macosx -O0 -global-isel=0 -fast-isel < %s | FileCheck %s
; RUN: llc -mtriple=arm64-apple-macosx -O0 -global-isel=0 -fast-isel=0 < %s | FileCheck %s
; RUN: llc -mtriple=arm64-apple-macosx -O2 < %s | FileCheck %s
; RUN: llc -mtriple=aarch64-linux-gnu -O2 < %s | FileCheck %s --check-prefix=ELF
; RUN: llc -mtriple=aarch64-linux-gnu -O0 < %s | FileCheck %s --check-prefix=ELF
; RUN: llc -mtriple=aarch64-linux-gnu -O0 -global-isel=0 -fast-isel < %s | FileCheck %s --check-prefix=ELF

define tailcc i64 @g(i64 %a0, i64 %a1, i64 %a2, i64 %a3, i64 %a4, i64 %a5, i64 %a6, i64 %a7, i64 %a8, i64 %a9) noinline {
  %s = add i64 %a8, %a9
  ret i64 %s
}

define swifttailcc i64 @gs(i64 %a0, i64 %a1, i64 %a2, i64 %a3, i64 %a4, i64 %a5, i64 %a6, i64 %a7, i64 %a8, i64 %a9) noinline {
  %s = add i64 %a8, %a9
  ret i64 %s
}

; %x is live across the call in a stack slot at -O0, and the copy into the
; join's slot was reloaded between the call and the destroy (#247777).
define i64 @f(i64 %x, i64 %y, i1 %c) noinline {
; CHECK-LABEL: _f:
; CHECK:       bl _g
; CHECK-NEXT:  sub sp, sp, #16
; ELF-LABEL:   f:
; ELF:         bl g
; ELF-NEXT:    sub sp, sp, #16
entry:
  br i1 %c, label %call, label %next
call:
  %r = call tailcc i64 @g(i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0)
  br label %next
next:
  %p = phi i64 [ %x, %call ], [ %y, %entry ]
  ret i64 %p
}

define i64 @fs(i64 %x, i64 %y, i1 %c) noinline {
; CHECK-LABEL: _fs:
; CHECK:       bl _gs
; CHECK-NEXT:  sub sp, sp, #16
; ELF-LABEL:   fs:
; ELF:         bl gs
; ELF-NEXT:    sub sp, sp, #16
entry:
  br i1 %c, label %call, label %next
call:
  %r = call swifttailcc i64 @gs(i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0)
  br label %next
next:
  %p = phi i64 [ %x, %call ], [ %y, %entry ]
  ret i64 %p
}

; An optnone caller (FastISel at -O2, GlobalISel's fallback) with the call in a
; loop and the accumulator spilled across it.
define i64 @loop(i64 %n) noinline optnone {
; CHECK-LABEL: _loop:
; CHECK:       bl _g
; CHECK-NEXT:  sub sp, sp, #16
; ELF-LABEL:   loop:
; ELF:         bl g
; ELF-NEXT:    sub sp, sp, #16
entry:
  br label %body
body:
  %i = phi i64 [ 0, %entry ], [ %i1, %body ]
  %acc = phi i64 [ 0, %entry ], [ %acc1, %body ]
  %t = call tailcc i64 @g(i64 1, i64 2, i64 3, i64 4, i64 5, i64 6, i64 7, i64 8, i64 9, i64 10)
  %acc1 = add i64 %acc, %t
  %i1 = add i64 %i, 1
  %done = icmp eq i64 %i1, %n
  br i1 %done, label %exit, label %body
exit:
  ret i64 %acc1
}

; The greedy allocator split the live range of %p2 and reloaded it between the
; call and the call frame destroy (#247777). The reload's frame index is
; resolved against the reserved SP, which is still higher by the popped amount.
declare tailcc void @pops([9 x i64])
declare tailcc void @other()
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)

define tailcc void @split(ptr %p0, ptr %p1, ptr %p2, ptr %p3, ptr %p4, ptr %p5, ptr %p6, ptr %p7, i64 %a, [9 x i64] %on.stack, ptr %p8, i1 %skip, i32 %b, ptr %p9, ptr %c, ptr %out) {
; CHECK-LABEL: _split:
; CHECK:       bl _pops
; CHECK-NEXT:  sub sp, sp, #80
; ELF-LABEL:   split:
; ELF:         bl pops
; ELF-NEXT:    sub sp, sp, #80
entry:
  store i64 0, ptr %p0, align 8
  br i1 %skip, label %done, label %call
call:
  call tailcc void @other()
  call tailcc void @pops([9 x i64] %on.stack)
  br label %done
done:
  store i64 %a, ptr %p0, align 8
  store i32 %b, ptr %p9, align 1
  store ptr %c, ptr %p8, align 8
  store ptr %p1, ptr %p2, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr %out, ptr %p0, i64 72, i1 false)
  ret void
}
