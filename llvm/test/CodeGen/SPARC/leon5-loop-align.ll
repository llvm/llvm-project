; RUN: llc -mtriple=sparc -mcpu=leon5 -asm-verbose=false < %s | FileCheck %s
; RUN: llc -mtriple=sparc -mcpu=leon5 -asm-verbose=false -enable-new-pm < %s \
; RUN:   | FileCheck %s
; RUN: llc -mtriple=sparc -mcpu=leon5 -mattr=-leon5-loop-align \
; RUN:   -asm-verbose=false < %s \
; RUN:   | FileCheck %s --check-prefix=OFF --implicit-check-not='.p2align 3'

;; List search: at offset 4 in a fetch word the compare after the byte load
;; does not pair with its branch. Aligning the block eight bytes before the
;; loop puts it at offset 0, which is estimated to save one cycle per
;; iteration on LEON5.

%node = type { ptr, ptr }

define ptr @find(ptr %head, i8 %key) nounwind {
; CHECK:       .p2align 3
; CHECK-NEXT:  .type find,@function
; CHECK-NEXT:  find:
; CHECK:       .p2align 3
; CHECK-NEXT:  and %o1, 255, %o1
; CHECK-NEXT:  ld [%o0+4], %o2
; CHECK-NEXT:  .LBB0_6:
; CHECK:       bne,a .LBB0_6
;
; OFF-LABEL:   find:
entry:
  %null = icmp eq ptr %head, null
  br i1 %null, label %done, label %loop

loop:
  %n = phi ptr [ %head, %entry ], [ %next, %cont ]
  %infop = getelementptr %node, ptr %n, i32 0, i32 1
  %info = load ptr, ptr %infop, align 4
  %bp = getelementptr i8, ptr %info, i32 1
  %b = load i8, ptr %bp, align 1
  %eq = icmp eq i8 %b, %key
  br i1 %eq, label %done, label %cont

cont:
  %next = load ptr, ptr %n, align 4
  %end = icmp eq ptr %next, null
  br i1 %end, label %done, label %loop

done:
  %r = phi ptr [ null, %entry ], [ %n, %loop ], [ null, %cont ]
  ret ptr %r
}

;; A function with inline assembly is left alone, since its size is only an
;; estimate.
define ptr @find_asm(ptr %head, i8 %key) nounwind {
; CHECK-LABEL: find_asm:
; CHECK-NOT:   .p2align
; CHECK:       ret
;
; OFF-LABEL:   find_asm:
entry:
  call void asm sideeffect "nop", ""()
  %null = icmp eq ptr %head, null
  br i1 %null, label %done, label %loop

loop:
  %n = phi ptr [ %head, %entry ], [ %next, %cont ]
  %infop = getelementptr %node, ptr %n, i32 0, i32 1
  %info = load ptr, ptr %infop, align 4
  %bp = getelementptr i8, ptr %info, i32 1
  %b = load i8, ptr %bp, align 1
  %eq = icmp eq i8 %b, %key
  br i1 %eq, label %done, label %cont

cont:
  %next = load ptr, ptr %n, align 4
  %end = icmp eq ptr %next, null
  br i1 %end, label %done, label %loop

done:
  %r = phi ptr [ null, %entry ], [ %n, %loop ], [ null, %cont ]
  ret ptr %r
}

;; A trap that flushes the register windows counts as a store but has no data
;; operand.
declare ptr @llvm.frameaddress.p0(i32 immarg)

define i32 @flush_windows(ptr %p, i32 %n, ptr %out) nounwind {
; CHECK:       .p2align 3
; CHECK-NEXT:  .type flush_windows,@function
; CHECK-NEXT:  flush_windows:
; CHECK:       .p2align 3
; CHECK-NEXT:  .LBB2_1:
; CHECK:       ld [%i3], %i4
; CHECK-NEXT:  be .LBB2_3
; CHECK-NEXT:  add %i4, %i0, %i0
; CHECK-NEXT:  ta 3
; CHECK:       bne .LBB2_1
;
; OFF-LABEL:   flush_windows:
entry:
  br label %loop

loop:
  %i = phi i32 [ %n, %entry ], [ %dec, %cont ]
  %acc = phi i32 [ 0, %entry ], [ %new, %cont ]
  %v0 = load volatile i32, ptr %out
  %v = load volatile i32, ptr %p
  %new = add i32 %v, %acc
  %break = icmp eq i32 %i, 42
  br i1 %break, label %exit, label %cont

cont:
  %a = call ptr @llvm.frameaddress.p0(i32 1)
  store volatile ptr %a, ptr %out
  %dec = sub i32 %i, 1
  %c = icmp eq i32 %dec, 0
  br i1 %c, label %exit, label %loop

exit:
  ret i32 %new
}
