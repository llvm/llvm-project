; RUN: llc -mtriple=x86_64-linux-android < %s | FileCheck -check-prefix=CHECK-X86-64 %s
; RUN: llc -mtriple=i686-linux-android < %s | FileCheck -check-prefix=CHECK-X86-32 %s

; A variable sized object means the call frame is not reserved in the prologue,
; so the outgoing argument area of each call is allocated at the call. A call
; frame of a page or more touches SP first and then probes each full page.

declare void @use(ptr)
declare void @take_small(ptr byval([4000 x i8]) align 8)
declare void @take_page(ptr byval([4096 x i8]) align 8)
declare void @take_large(ptr byval([10000 x i8]) align 8)

; Less than a page of outgoing arguments is not probed.
define void @call_small(i32 %n, ptr %b) #0 {
; CHECK-X86-64-LABEL: call_small:
; CHECK-X86-64:       callq use@PLT
; CHECK-X86-64-NEXT:  subq $4000, %rsp
; CHECK-X86-64-NOT:   $0, (%rsp)
; CHECK-X86-64:       callq take_small@PLT
;
; CHECK-X86-32-LABEL: call_small:
; CHECK-X86-32:       calll use@PLT
; CHECK-X86-32-NEXT:  subl $3984, %esp
; CHECK-X86-32-NOT:   $0, (%esp)
; CHECK-X86-32:       calll take_small@PLT
  %p = alloca i8, i32 %n, align 16
  call void @use(ptr %p)
  call void @take_small(ptr byval([4000 x i8]) align 8 %b)
  ret void
}

; A whole page is probed. On i686 the previous call's 16 byte cleanup is merged
; into the adjustment, which leaves it under a page.
define void @call_page(i32 %n, ptr %b) #0 {
; CHECK-X86-64-LABEL: call_page:
; CHECK-X86-64:       callq use@PLT
; CHECK-X86-64-NEXT:  xorq $0, (%rsp)
; CHECK-X86-64-NEXT:  subq $4096, %rsp
; CHECK-X86-64-NEXT:  movq $0, (%rsp)
; CHECK-X86-64-NOT:   subq $
; CHECK-X86-64:       callq take_page@PLT
;
; CHECK-X86-32-LABEL: call_page:
; CHECK-X86-32:       calll use@PLT
; CHECK-X86-32-NEXT:  subl $4080, %esp
; CHECK-X86-32-NOT:   $0, (%esp)
; CHECK-X86-32:       calll take_page@PLT
  %p = alloca i8, i32 %n, align 16
  call void @use(ptr %p)
  call void @take_page(ptr byval([4096 x i8]) align 8 %b)
  ret void
}

; Every full page is probed, and the tail of less than a page is not.
define void @call_large(i32 %n, ptr %b) #0 {
; CHECK-X86-64-LABEL: call_large:
; CHECK-X86-64:       callq use@PLT
; CHECK-X86-64-NEXT:  xorq $0, (%rsp)
; CHECK-X86-64-NEXT:  subq $4096, %rsp
; CHECK-X86-64-NEXT:  movq $0, (%rsp)
; CHECK-X86-64-NEXT:  subq $4096, %rsp
; CHECK-X86-64-NEXT:  movq $0, (%rsp)
; CHECK-X86-64-NEXT:  subq $1808, %rsp
; CHECK-X86-64-NOT:   movq $0, (%rsp)
; CHECK-X86-64:       callq take_large@PLT
;
; CHECK-X86-32-LABEL: call_large:
; CHECK-X86-32:       calll use@PLT
; CHECK-X86-32-NEXT:  xorl $0, (%esp)
; CHECK-X86-32-NEXT:  subl $4096, %esp
; CHECK-X86-32-NEXT:  movl $0, (%esp)
; CHECK-X86-32-NEXT:  subl $4096, %esp
; CHECK-X86-32-NEXT:  movl $0, (%esp)
; CHECK-X86-32-NEXT:  subl $1792, %esp
; CHECK-X86-32-NOT:   movl $0, (%esp)
; CHECK-X86-32:       calll take_large@PLT
  %p = alloca i8, i32 %n, align 16
  call void @use(ptr %p)
  call void @take_large(ptr byval([10000 x i8]) align 8 %b)
  ret void
}

; Without inline probing the call frame stays a single adjustment.
define void @call_large_no_probe(i32 %n, ptr %b) {
; CHECK-X86-64-LABEL: call_large_no_probe:
; CHECK-X86-64:       callq use@PLT
; CHECK-X86-64-NEXT:  subq $10000, %rsp
; CHECK-X86-64-NOT:   $0, (%rsp)
; CHECK-X86-64:       callq take_large@PLT
;
; CHECK-X86-32-LABEL: call_large_no_probe:
; CHECK-X86-32-NOT:   $0, (%esp)
; CHECK-X86-32:       calll take_large@PLT
  %p = alloca i8, i32 %n, align 16
  call void @use(ptr %p)
  call void @take_large(ptr byval([10000 x i8]) align 8 %b)
  ret void
}

attributes #0 = { "probe-stack"="inline-asm" }
