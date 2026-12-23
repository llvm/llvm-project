; RUN: llc -mtriple=x86_64-linux-gnux32 -relocation-model=pic -mattr=+nf %s -filetype=obj -o %t.o
; RUN: llvm-objdump --no-print-imm-hex -dr %t.o | FileCheck %s --check-prefix=NOAPXREL
; RUN: llc -mtriple=x86_64-linux-gnux32 -relocation-model=pic -mattr=+nf,+ndd %s -filetype=obj -o %t.o
; RUN: llvm-objdump --no-print-imm-hex -dr %t.o | FileCheck %s --check-prefix=NOAPXREL
; RUN: llc -mtriple=x86_64-linux-gnux32 -relocation-model=pic -mattr=+ndd %s -filetype=obj -o %t.o
; RUN: llvm-objdump --no-print-imm-hex -dr %t.o | FileCheck %s --check-prefix=NOAPXREL
; RUN: llc -mtriple=x86_64-linux-gnux32 -relocation-model=pic -mattr=+nf %s -filetype=obj -o %t.o -x86-enable-apx-for-relocation=true
; RUN: llvm-objdump --no-print-imm-hex -dr %t.o | FileCheck %s --check-prefix=APXREL-NF
; RUN: llc -mtriple=x86_64-linux-gnux32 -relocation-model=pic -mattr=+ndd %s -filetype=obj -o %t.o -x86-enable-apx-for-relocation=true
; RUN: llvm-objdump --no-print-imm-hex -dr %t.o | FileCheck %s --check-prefix=APXREL-NDD

; Like reloc-nf.ll, for x32, where a GOT slot holds a 32-bit pointer and the
; ALU op is 32-bit.

@g = external global [8 x i32]

define i32 @add_g(i32 %x, i32 %y, ptr %o) {
; NOAPXREL-LABEL: <add_g>:
; NOAPXREL-NOT:  {nf}
; NOAPXREL:      R_X86_64_GOTPCRELX g-0x4
; NOAPXREL-NOT:  R_X86_64_GOTPCREL{{$|[[:space:]]}}
;
; APXREL-NF-LABEL:  <add_g>:
; APXREL-NF:        {nf} addl (%rip), %edi
; APXREL-NF-NEXT:   R_X86_64_GOTPCREL g-0x4
;
; APXREL-NDD-LABEL: <add_g>:
; APXREL-NDD:       addl (%rip), %edi, %eax
; APXREL-NDD-NEXT:  R_X86_64_GOTPCREL g-0x4
entry:
  %c1 = icmp eq i32 %x, %y
  br i1 %c1, label %t, label %e
t:
  %p = ptrtoint ptr @g to i32
  %a = add i32 %x, %p
  store i32 %a, ptr %o
  %c2 = icmp eq i32 %x, %y
  %z = zext i1 %c2 to i32
  ret i32 %z
e:
  ret i32 7
}

define i32 @sub_g(i32 %x, i32 %y, ptr %o) {
; NOAPXREL-LABEL: <sub_g>:
; NOAPXREL-NOT:  {nf}
; NOAPXREL:      R_X86_64_GOTPCRELX g-0x4
; NOAPXREL-NOT:  R_X86_64_GOTPCREL{{$|[[:space:]]}}
;
; APXREL-NF-LABEL:  <sub_g>:
; APXREL-NF:        {nf} subl (%rip), %edi
; APXREL-NF-NEXT:   R_X86_64_GOTPCREL g-0x4
;
; APXREL-NDD-LABEL: <sub_g>:
; APXREL-NDD:       subl (%rip), %edi, %eax
; APXREL-NDD-NEXT:  R_X86_64_GOTPCREL g-0x4
entry:
  %c1 = icmp eq i32 %x, %y
  br i1 %c1, label %t, label %e
t:
  %p = ptrtoint ptr @g to i32
  %a = sub i32 %x, %p
  store i32 %a, ptr %o
  %c2 = icmp eq i32 %x, %y
  %z = zext i1 %c2 to i32
  ret i32 %z
e:
  ret i32 7
}

define i32 @and_g(i32 %x, i32 %y, ptr %o) {
; NOAPXREL-LABEL: <and_g>:
; NOAPXREL-NOT:  {nf}
; NOAPXREL:      R_X86_64_GOTPCRELX g-0x4
; NOAPXREL-NOT:  R_X86_64_GOTPCREL{{$|[[:space:]]}}
;
; APXREL-NF-LABEL:  <and_g>:
; APXREL-NF:        {nf} andl (%rip), %edi
; APXREL-NF-NEXT:   R_X86_64_GOTPCREL g-0x4
;
; APXREL-NDD-LABEL: <and_g>:
; APXREL-NDD:       andl (%rip), %edi, %eax
; APXREL-NDD-NEXT:  R_X86_64_GOTPCREL g-0x4
entry:
  %c1 = icmp eq i32 %x, %y
  br i1 %c1, label %t, label %e
t:
  %p = ptrtoint ptr @g to i32
  %a = and i32 %x, %p
  store i32 %a, ptr %o
  %c2 = icmp eq i32 %x, %y
  %z = zext i1 %c2 to i32
  ret i32 %z
e:
  ret i32 7
}

define i32 @xor_g(i32 %x, i32 %y, ptr %o) {
; NOAPXREL-LABEL: <xor_g>:
; NOAPXREL-NOT:  {nf}
; NOAPXREL:      R_X86_64_GOTPCRELX g-0x4
; NOAPXREL-NOT:  R_X86_64_GOTPCREL{{$|[[:space:]]}}
;
; APXREL-NF-LABEL:  <xor_g>:
; APXREL-NF:        {nf} xorl (%rip), %edi
; APXREL-NF-NEXT:   R_X86_64_GOTPCREL g-0x4
;
; APXREL-NDD-LABEL: <xor_g>:
; APXREL-NDD:       xorl (%rip), %edi, %eax
; APXREL-NDD-NEXT:  R_X86_64_GOTPCREL g-0x4
entry:
  %c1 = icmp eq i32 %x, %y
  br i1 %c1, label %t, label %e
t:
  %p = ptrtoint ptr @g to i32
  %a = xor i32 %x, %p
  store i32 %a, ptr %o
  %c2 = icmp eq i32 %x, %y
  %z = zext i1 %c2 to i32
  ret i32 %z
e:
  ret i32 7
}

define i32 @or_g(i32 %x, i32 %y, ptr %o) {
; NOAPXREL-LABEL: <or_g>:
; NOAPXREL-NOT:  {nf}
; NOAPXREL:      R_X86_64_GOTPCRELX g-0x4
; NOAPXREL-NOT:  R_X86_64_GOTPCREL{{$|[[:space:]]}}
;
; APXREL-NF-LABEL:  <or_g>:
; APXREL-NF:        {nf} orl (%rip), %edi
; APXREL-NF-NEXT:   R_X86_64_GOTPCREL g-0x4
;
; APXREL-NDD-LABEL: <or_g>:
; APXREL-NDD:       orl (%rip), %edi, %eax
; APXREL-NDD-NEXT:  R_X86_64_GOTPCREL g-0x4
entry:
  %c1 = icmp eq i32 %x, %y
  br i1 %c1, label %t, label %e
t:
  %p = ptrtoint ptr @g to i32
  %a = or i32 %x, %p
  store i32 %a, ptr %o
  %c2 = icmp eq i32 %x, %y
  %z = zext i1 %c2 to i32
  ret i32 %z
e:
  ret i32 7
}
