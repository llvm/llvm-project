; RUN: llc -mtriple=x86_64 -relocation-model=pic -mattr=+nf %s -filetype=obj -o %t.o
; RUN: llvm-objdump --no-print-imm-hex -dr %t.o | FileCheck %s --check-prefix=NOAPXREL
; RUN: llc -mtriple=x86_64 -relocation-model=pic -mattr=+nf,+ndd %s -filetype=obj -o %t.o
; RUN: llvm-objdump --no-print-imm-hex -dr %t.o | FileCheck %s --check-prefix=NOAPXREL
; RUN: llc -mtriple=x86_64 -relocation-model=pic -mattr=+ndd %s -filetype=obj -o %t.o
; RUN: llvm-objdump --no-print-imm-hex -dr %t.o | FileCheck %s --check-prefix=NOAPXREL
; RUN: llc -mtriple=x86_64-linux-gnux32 -relocation-model=pic -mattr=+nf,+ndd %s -filetype=obj -o %t.o
; RUN: llvm-objdump --no-print-imm-hex -dr %t.o | FileCheck %s --check-prefix=NOAPXREL
; RUN: llc -mtriple=x86_64 -relocation-model=pic -mattr=+nf,+ndd %s -filetype=obj -o %t.o -x86-enable-apx-for-relocation=true
; RUN: llvm-objdump --no-print-imm-hex -dr %t.o | FileCheck %s --check-prefix=APXREL

; An ALU op on a GOT slot has dead flags here, so peephole-opt can turn it
; into its NF form, and with NDD ISel picks the NDD form. Both are EVEX, which
; gets a plain R_X86_64_GOTPCREL the linker cannot relax. Without
; -x86-enable-apx-for-relocation the GOT access keeps the relaxable
; (REX_)GOTPCRELX that the same code gets without APX.

@g = external global [8 x i32]

define i64 @add_g(i64 %x, i64 %y, ptr %o) {
; NOAPXREL-LABEL: <add_g>:
; NOAPXREL-NOT:  {nf}
; NOAPXREL:      R_X86_64_{{(REX_)?}}GOTPCRELX g-0x4
; NOAPXREL-NOT:  R_X86_64_GOTPCREL{{$|[[:space:]]}}
;
; APXREL-LABEL:  <add_g>:
; APXREL:        {nf} addq (%rip), %rdi
; APXREL-NEXT:   R_X86_64_GOTPCREL g-0x4
entry:
  %c1 = icmp eq i64 %x, %y
  br i1 %c1, label %t, label %e
t:
  %p = ptrtoint ptr @g to i64
  %a = add i64 %x, %p
  store i64 %a, ptr %o
  %c2 = icmp eq i64 %x, %y
  %z = zext i1 %c2 to i64
  ret i64 %z
e:
  ret i64 7
}

define i64 @sub_g(i64 %x, i64 %y, ptr %o) {
; NOAPXREL-LABEL: <sub_g>:
; NOAPXREL-NOT:  {nf}
; NOAPXREL:      R_X86_64_{{(REX_)?}}GOTPCRELX g-0x4
; NOAPXREL-NOT:  R_X86_64_GOTPCREL{{$|[[:space:]]}}
;
; APXREL-LABEL:  <sub_g>:
; APXREL:        {nf} subq (%rip), %rdi
; APXREL-NEXT:   R_X86_64_GOTPCREL g-0x4
entry:
  %c1 = icmp eq i64 %x, %y
  br i1 %c1, label %t, label %e
t:
  %p = ptrtoint ptr @g to i64
  %a = sub i64 %x, %p
  store i64 %a, ptr %o
  %c2 = icmp eq i64 %x, %y
  %z = zext i1 %c2 to i64
  ret i64 %z
e:
  ret i64 7
}

define i64 @and_g(i64 %x, i64 %y, ptr %o) {
; NOAPXREL-LABEL: <and_g>:
; NOAPXREL-NOT:  {nf}
; NOAPXREL:      R_X86_64_{{(REX_)?}}GOTPCRELX g-0x4
; NOAPXREL-NOT:  R_X86_64_GOTPCREL{{$|[[:space:]]}}
;
; APXREL-LABEL:  <and_g>:
; APXREL:        {nf} andq (%rip), %rdi
; APXREL-NEXT:   R_X86_64_GOTPCREL g-0x4
entry:
  %c1 = icmp eq i64 %x, %y
  br i1 %c1, label %t, label %e
t:
  %p = ptrtoint ptr @g to i64
  %a = and i64 %x, %p
  store i64 %a, ptr %o
  %c2 = icmp eq i64 %x, %y
  %z = zext i1 %c2 to i64
  ret i64 %z
e:
  ret i64 7
}

define i64 @xor_g(i64 %x, i64 %y, ptr %o) {
; NOAPXREL-LABEL: <xor_g>:
; NOAPXREL-NOT:  {nf}
; NOAPXREL:      R_X86_64_{{(REX_)?}}GOTPCRELX g-0x4
; NOAPXREL-NOT:  R_X86_64_GOTPCREL{{$|[[:space:]]}}
;
; APXREL-LABEL:  <xor_g>:
; APXREL:        {nf} xorq (%rip), %rdi
; APXREL-NEXT:   R_X86_64_GOTPCREL g-0x4
entry:
  %c1 = icmp eq i64 %x, %y
  br i1 %c1, label %t, label %e
t:
  %p = ptrtoint ptr @g to i64
  %a = xor i64 %x, %p
  store i64 %a, ptr %o
  %c2 = icmp eq i64 %x, %y
  %z = zext i1 %c2 to i64
  ret i64 %z
e:
  ret i64 7
}

define i64 @or_g(i64 %x, i64 %y, ptr %o) {
; NOAPXREL-LABEL: <or_g>:
; NOAPXREL-NOT:  {nf}
; NOAPXREL:      R_X86_64_{{(REX_)?}}GOTPCRELX g-0x4
; NOAPXREL-NOT:  R_X86_64_GOTPCREL{{$|[[:space:]]}}
;
; APXREL-LABEL:  <or_g>:
; APXREL:        {nf} orq (%rip), %rdi
; APXREL-NEXT:   R_X86_64_GOTPCREL g-0x4
entry:
  %c1 = icmp eq i64 %x, %y
  br i1 %c1, label %t, label %e
t:
  %p = ptrtoint ptr @g to i64
  %a = or i64 %x, %p
  store i64 %a, ptr %o
  %c2 = icmp eq i64 %x, %y
  %z = zext i1 %c2 to i64
  ret i64 %z
e:
  ret i64 7
}
