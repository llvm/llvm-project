; RUN: llc -mtriple=hexagon-unknown-linux-musl < %s | FileCheck %s

; Call being modeled: skip_r5(1, 2, 3, 4, 5, 6LL, 42)
;   a..e = r0..r4 = 1..5
;   r5   reserved by CC_SkipOdd; f = 6 (long long) has no free register pair,
;        so f is passed on the stack
;   42   variadic int, on the stack after f
;
; After the fix: no variadic argument is in a register, so there is no register
; save area. cur, end, and overflow all point at the first stack variadic argument.
;
;   high addresses
;   S+8     42 (variadic int, stack)               <- cur, end, overflow
;   S+0     f = 6 (long long, stack argument)
;           ----------- S = caller's SP at the call -----------
;
; Before the fix: the register save area is [S+4, S+8) and holds r5, which
; overlaps the high word of f. cur points at the saved r5, while end and
; overflow still point at S+8.
;
;   high addresses
;   S+8     42 (variadic int, stack)               <- end, overflow
;   S+4     r5  ]  register save area (overlaps f.hi)  <- cur
;   S+0     f = 6 (long long, stack argument)

; CHECK-LABEL: skip_r5:
; CHECK-NOT: = r5
; CHECK: r0 = add(r29,#24)
; CHECK-NEXT: memw(r29+#8) = r0.new
; CHECK: memw(r29+#4) = r0
; CHECK-NEXT: memw(r29+#0) = r0

%struct.__va_list_tag = type { ptr, ptr, ptr }

define void @skip_r5(i32 %a, i32 %b, i32 %c, i32 %d, i32 %e, i64 %f, ...) {
  %ap = alloca [1 x %struct.__va_list_tag], align 8
  call void @llvm.va_start(ptr %ap)
  call void @llvm.va_end(ptr %ap)
  ret void
}

declare void @llvm.va_start(ptr)
declare void @llvm.va_end(ptr)
