# RUN: llvm-mc -triple x86_64 %s | FileCheck %s --check-prefix=ASM
# RUN: llvm-mc -filetype=obj -triple=x86_64 %s -o %t
# RUN: llvm-readelf -S %t | FileCheck %s

# ASM:   .section .linkorder,"ao",@progbits,0
# CHECK: Name       Type     {{.*}} ES Flg Lk
# CHECK: .linkorder PROGBITS {{.*}} 00  AL  0
.section .linkorder,"ao",@progbits,0

## A SHF_LINK_ORDER section may optionally specify an entry size (sh_entsize)
## before the linked-to symbol, without being mergeable (SHF_MERGE).
# ASM:   .section .nosize,"ao",@progbits,foo
# ASM:   .section .tbl,"ao",@progbits,12,foo
# ASM:   .section .tbl0,"ao",@progbits,8,0
# ASM:   .section .tblm,"aMo",@progbits,12,foo
# ASM:   .section .tblu,"ao",@progbits,12,foo,unique,1
# ASM:   .section .tblu,"ao",@progbits,0,unique,2
# CHECK: .nosize    PROGBITS {{.*}} 00  AL  [[#TEXT:]]
# CHECK: .tbl       PROGBITS {{.*}} 0c  AL  [[#TEXT]]
# CHECK: .tbl0      PROGBITS {{.*}} 08  AL  0
# CHECK: .tblm      PROGBITS {{.*}} 0c AML  [[#TEXT]]
# CHECK: .tblu      PROGBITS {{.*}} 0c  AL  [[#TEXT]]
# CHECK: .tblu      PROGBITS {{.*}} 00  AL  0
.text
foo:
  nop
.section .nosize,"ao",@progbits,foo
.section .tbl,"ao",@progbits,12,foo
  .long foo - ., 0, 0
.section .tbl0,"ao",@progbits,8,0
.section .tblm,"aMo",@progbits,12,foo
## A zero linked-to operand may be followed by a unique ID.
.section .tblu,"ao",@progbits,12,foo,unique,1
.section .tblu,"ao",@progbits,0,unique,2
