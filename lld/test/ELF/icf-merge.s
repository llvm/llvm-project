# REQUIRES: x86

# RUN: rm -rf %t && split-file %s %t
# RUN: llvm-mc -filetype=obj -triple=x86_64-unknown-linux %t/base.s -o %t.o
# RUN: llvm-mc -filetype=obj -triple=x86_64-unknown-linux %S/Inputs/icf-merge.s -o %t1
# RUN: ld.lld %t.o %t1 -o /dev/null --icf=all --print-icf-sections | FileCheck %s

# RUN: llvm-mc -filetype=obj -triple=x86_64-unknown-linux %S/Inputs/icf-merge2.s -o %t2
# RUN: ld.lld %t.o %t2 -o %t3.out --icf=all --print-icf-sections | FileCheck --check-prefix=NOMERGE %s

# RUN: llvm-mc -filetype=obj -triple=x86_64-unknown-linux %S/Inputs/icf-merge3.s -o %t3
# RUN: ld.lld %t.o %t3 -o %t3.out --icf=all --print-icf-sections | FileCheck --check-prefix=NOMERGE %s

# CHECK: selected section {{.*}}:(.text.f1)
# CHECK:   removing identical section {{.*}}:(.text.f2)

# NOMERGE-NOT: selected section {{.*}}:(.text.f)

## REL relocations into merge sections use implicit addends.
# RUN: cd %t
# RUN: llvm-mc -filetype=obj -triple=i386 rel-a.s -o rel-a.o
# RUN: llvm-mc -filetype=obj -triple=i386 rel-b.s -o rel-b.o
# RUN: ld.lld rel-a.o rel-b.o --icf=all --print-icf-sections | \
# RUN:   FileCheck %s --check-prefix=REL --implicit-check-not=section
# REL:      selected section rel-a.o:(.data.rel.ro.same1)
# REL-NEXT:   removing identical section rel-b.o:(.data.rel.ro.same2)

#--- base.s
.section .rodata.str,"aMS",@progbits,1
foo:
.asciz "foo"
.asciz "string 1"
.asciz "string 2"

.section .text.f1,"ax"
.globl f1
f1:
lea foo+42(%rip), %rax

#--- rel-a.s
.globl _start
_start:
  ret

.section .rodata.str,"aMS",@progbits,1
.asciz "common"
.asciz "foo"

.section .rodata.str2,"aMS",@progbits,1
.asciz "aaa"
.asciz "same"

.section .data.rel.ro.diff1,"aw"
.long .rodata.str+7

.section .data.rel.ro.same1,"aw"
.long .rodata.str2+4

#--- rel-b.s
.section .rodata.str,"aMS",@progbits,1
.asciz "common"
.asciz "bar"

.section .rodata.str2,"aMS",@progbits,1
.asciz "bbb"
.asciz "same"

.section .data.rel.ro.diff2,"aw"
.long .rodata.str+7

.section .data.rel.ro.same2,"aw"
.long .rodata.str2+4
