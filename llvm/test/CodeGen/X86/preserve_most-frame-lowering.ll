; RUN: llc < %s -mtriple=x86_64-unknown-linux-gnu -verify-machineinstrs | FileCheck %s --check-prefix=LINUX
; RUN: llc < %s -mtriple=x86_64-pc-windows-msvc -verify-machineinstrs | FileCheck %s --check-prefix=WIN64
; RUN: llc < %s -mtriple=x86_64-linux-gnux32 -verify-machineinstrs | FileCheck %s --check-prefix=X32

; In a void preserve_mostcc function, %rax is a callee-saved register (not an
; entry live-in). Verify that isEAXLiveIn treats %rax as live so >2GB stack
; frame adjustments in emitSPUpdate do not clobber %rax in the prologue.
define preserve_mostcc void @large_stack_preserve_most() nounwind {
; LINUX-LABEL: large_stack_preserve_most:
; LINUX-NOT:   movabsq {{.*}}, %rax
; LINUX:       subq $2147483647, %rsp
; LINUX-NEXT:  subq $852516249, %rsp
; LINUX-NEXT:  movb $1, -112(%rsp)
; LINUX-NEXT:  movl $2999999896, %r11d
; LINUX-NEXT:  addq %r11, %rsp
; LINUX-NEXT:  retq
;
; WIN64-LABEL: large_stack_preserve_most:
; WIN64:       pushq %rax
; WIN64-NEXT:  movl $3000000016, %eax
; WIN64-NEXT:  callq __chkstk
; WIN64-NEXT:  subq %rax, %rsp
; WIN64-NEXT:  movabsq $3000000016, %rax
; WIN64-NEXT:  movq (%rsp,%rax), %rax
; WIN64-NEXT:  movb $1, 16(%rsp)
; WIN64-NEXT:  movl $3000000024, %r11d
; WIN64-NEXT:  addq %r11, %rsp
; WIN64-NEXT:  retq
  %a = alloca [3000000000 x i8], align 16
  store volatile i8 1, ptr %a, align 16
  ret void
}

; Verify that isEAXLiveIn also causes emitStackProbeCall to save and restore
; callee-saved %rax around __probestack in a void preserve_mostcc function.
define preserve_mostcc void @probe_stack_call_preserve_most() "probe-stack"="__probestack" nounwind {
; LINUX-LABEL: probe_stack_call_preserve_most:
; LINUX:       pushq %rax
; LINUX-NEXT:  movl $8192, %eax
; LINUX-NEXT:  callq __probestack
; LINUX-NEXT:  subq %rax, %rsp
; LINUX-NEXT:  movq 8192(%rsp), %rax
; LINUX:       retq
  %a = alloca [8192 x i8], align 16
  store volatile i8 1, ptr %a, align 16
  ret void
}

; When %rax is already saved by spillCalleeSavedRegisters, isEAXLiveIn must not
; trigger a duplicate push of %rax around the stack probe call.
define preserve_mostcc void @probe_stack_call_preserve_most_uses_rax() "probe-stack"="__probestack" nounwind {
; LINUX-LABEL: probe_stack_call_preserve_most_uses_rax:
; LINUX:       pushq %rax
; LINUX-NEXT:  movl $8192, %eax
; LINUX-NEXT:  callq __probestack
; LINUX-NEXT:  subq %rax, %rsp
; LINUX-NEXT:  #APP
; LINUX-NEXT:  #NO_APP
; LINUX-NEXT:  movq %rax, (%rsp)
; LINUX-NEXT:  addq $8192, %rsp
; LINUX-NEXT:  popq %rax
; LINUX-NEXT:  retq
;
; WIN64-LABEL: probe_stack_call_preserve_most_uses_rax:
; WIN64:       pushq %rax
; WIN64-NEXT:  movl $8192, %eax
; WIN64-NEXT:  callq __probestack
; WIN64-NEXT:  subq %rax, %rsp
; WIN64-NEXT:  #APP
; WIN64-NEXT:  #NO_APP
; WIN64-NEXT:  movq %rax, (%rsp)
; WIN64-NEXT:  addq $8192, %rsp
; WIN64-NEXT:  popq %rax
; WIN64-NEXT:  retq
  %a = alloca [8192 x i8], align 16
  %r = call i64 asm sideeffect "", "={rax}"()
  store volatile i64 %r, ptr %a, align 16
  ret void
}

; In preserve_nonecc, %r11 holds the 11th GPR argument. Verify that
; emitStackProbeInlineGenericLoop selects an available scratch register (%r10
; or %rax) or saves/restores %r11 when all of %r11, %r10, and %rax are in use.
define preserve_nonecc i64 @inline_probe_preserve_none_11args(i64 %a1, i64 %a2, i64 %a3, i64 %a4, i64 %a5, i64 %a6, i64 %a7, i64 %a8, i64 %a9, i64 %a10, i64 %a11) "probe-stack"="inline-asm" nounwind {
; LINUX-LABEL: inline_probe_preserve_none_11args:
; LINUX:       movq %rsp, %r10
; LINUX-NEXT:  subq $36864, %r10
; LINUX:       cmpq %r10, %rsp
; LINUX:       movq %r11, %rax
; LINUX:       retq
  %a = alloca [40960 x i8], align 16
  store volatile i8 1, ptr %a, align 16
  ret i64 %a11
}

define preserve_nonecc i64 @inline_probe_preserve_none_11args_nest(i64 %a1, i64 %a2, i64 %a3, i64 %a4, i64 %a5, i64 %a6, i64 %a7, i64 %a8, i64 %a9, i64 %a10, i64 %a11, i64 %unused_a12, ptr nest %chain) "probe-stack"="inline-asm" nounwind {
; LINUX-LABEL: inline_probe_preserve_none_11args_nest:
; LINUX:       movq %rsp, %rax
; LINUX-NEXT:  subq $36864, %rax
; LINUX:       cmpq %rax, %rsp
; LINUX:       leaq (%r11,%r10), %rax
; LINUX:       retq
  %a = alloca [40960 x i8], align 16
  store volatile i8 1, ptr %a, align 16
  %c = ptrtoint ptr %chain to i64
  %sum = add i64 %a11, %c
  ret i64 %sum
}

define preserve_nonecc i64 @inline_probe_preserve_none_12args_nest(i64 %a1, i64 %a2, i64 %a3, i64 %a4, i64 %a5, i64 %a6, i64 %a7, i64 %a8, i64 %a9, i64 %a10, i64 %a11, i64 %a12, ptr nest %chain) "probe-stack"="inline-asm" nounwind {
; LINUX-LABEL: inline_probe_preserve_none_12args_nest:
; LINUX:       subq $4096, %rsp
; LINUX-NEXT:  movq %r11, (%rsp)
; LINUX-NEXT:  movq %rsp, %r11
; LINUX-NEXT:  subq $32768, %r11
; LINUX:       cmpq %r11, %rsp
; LINUX:       subq $3976, %rsp
; LINUX-NEXT:  movq 36744(%rsp), %r11
; LINUX:       retq
;
; X32-LABEL: inline_probe_preserve_none_12args_nest:
; X32:       subl $4096, %esp
; X32-NEXT:  movq %r11, (%esp)
; X32-NEXT:  movl %esp, %r11d
; X32-NEXT:  subl $32768, %r11d
; X32:       cmpl %r11d, %esp
; X32:       subl $3976, %esp
; X32-NEXT:  movq 36744(%esp), %r11
; X32:       retq
  %a = alloca [40960 x i8], align 16
  store volatile i8 1, ptr %a, align 16
  %c = ptrtoint ptr %chain to i64
  %s1 = add i64 %a11, %a12
  %s2 = add i64 %s1, %c
  ret i64 %s2
}

; Verify that has128ByteRedZone disables the 128-byte red zone on Windows
; x86_64 targets regardless of calling convention (including preserve_mostcc
; and preserve_nonecc).
define preserve_mostcc void @win64_no_redzone_preserve_most() nounwind {
; WIN64-LABEL: win64_no_redzone_preserve_most:
; WIN64:       pushq %rax
; WIN64-NEXT:  movl $42, 4(%rsp)
; WIN64-NEXT:  popq %r11
; WIN64-NEXT:  retq
  %a = alloca i32, align 4
  store volatile i32 42, ptr %a, align 4
  ret void
}

define preserve_nonecc void @win64_no_redzone_preserve_none() nounwind {
; WIN64-LABEL: win64_no_redzone_preserve_none:
; WIN64:       pushq %rax
; WIN64-NEXT:  movl $42, 4(%rsp)
; WIN64-NEXT:  popq %rax
; WIN64-NEXT:  retq
  %a = alloca i32, align 4
  store volatile i32 42, ptr %a, align 4
  ret void
}

define preserve_nonecc i64 @inline_probe_preserve_none_huge_spill(i64 %a1, i64 %a2, i64 %a3, i64 %a4, i64 %a5, i64 %a6, i64 %a7, i64 %a8, i64 %a9, i64 %a10, i64 %a11, i64 %a12, ptr nest %chain) "probe-stack"="inline-asm" nounwind {
; LINUX-LABEL: inline_probe_preserve_none_huge_spill:
; LINUX:       subq $4096, %rsp
; LINUX-NEXT:  movq %r11, (%rsp)
; LINUX-NEXT:  movabsq $-2999992320, %r11
; LINUX-NEXT:  addq %rsp, %r11
; LINUX:       cmpq %r11, %rsp
; LINUX:       subq $3480, %rsp
; LINUX-NEXT:  movabsq $2999995800, %r11
; LINUX-NEXT:  movq (%rsp,%r11), %r11
; LINUX:       retq
;
; X32-LABEL: inline_probe_preserve_none_huge_spill:
; X32:       subl $4096, %esp
; X32-NEXT:  movq %r11, (%esp)
; X32-NEXT:  movl %esp, %r11d
; X32-NEXT:  subl $2999992320, %r11d
; X32:       cmpl %r11d, %esp
; X32:       subl $3480, %esp
; X32-NEXT:  movq -1294971496(%esp), %r11
; X32:       retq
  %a = alloca [3000000000 x i8], align 16
  store volatile i8 1, ptr %a, align 16
  %c = ptrtoint ptr %chain to i64
  %s1 = add i64 %a11, %a12
  %s2 = add i64 %s1, %c
  ret i64 %s2
}

define void @inline_probe_reserved_r11() "probe-stack"="inline-asm" "target-features"="+reserve-r11" nounwind {
; LINUX-LABEL: inline_probe_reserved_r11:
; LINUX:       movq %rsp, %r10
; LINUX-NEXT:  subq $36864, %r10
; LINUX:       cmpq %r10, %rsp
; LINUX:       retq
  %a = alloca [40960 x i8], align 16
  store volatile i8 1, ptr %a, align 16
  ret void
}

@shrink_wrap_cond = dso_local global i64 0

define preserve_allcc void @inline_probe_shrink_wrap_preserve_all_nest(ptr nest %n) "probe-stack"="inline-asm" "target-features"="+reserve-r11" nounwind {
; LINUX-LABEL: inline_probe_shrink_wrap_preserve_all_nest:
; LINUX:       pushq %r10
; LINUX-NEXT:  pushq %rax
; LINUX-NEXT:  movq %rsp, %rax
; LINUX-NEXT:  subq $36864, %rax
; LINUX:       cmpq %rax, %rsp
; LINUX:       movq (%r10), %rax
; LINUX:       popq %rax
; LINUX-NEXT:  popq %r10
;
; WIN64-LABEL: inline_probe_shrink_wrap_preserve_all_nest:
; WIN64:       pushq %r10
; WIN64-NEXT:  pushq %rax
; WIN64-NEXT:  movl $40968, %eax
; WIN64-NEXT:  callq "inline-asm"
; WIN64-NEXT:  subq %rax, %rsp
; WIN64:       movq (%r10), %rax
; WIN64:       popq %rax
; WIN64-NEXT:  popq %r10
entry:
  %arr = alloca [40960 x i8], align 16
  %cond = load i64, ptr @shrink_wrap_cond, align 8
  %cmp = icmp eq i64 %cond, 0
  br i1 %cmp, label %fast, label %cold

fast:
  ret void

cold:
  %v = load volatile i64, ptr %n, align 8
  %x = call i64 asm sideeffect "", "={r10}"()
  %s = add i64 %v, %x
  store volatile i64 %s, ptr %arr, align 16
  ret void
}

