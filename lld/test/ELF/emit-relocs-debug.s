# REQUIRES: x86
## Test --emit-relocs handles .debug*

# RUN: llvm-mc -filetype=obj -triple=x86_64 %s -o %t.o
# RUN: ld.lld --emit-relocs %t.o -o %t
# RUN: llvm-readobj -r %t | FileCheck %s
## --branch-to-branch, the default at -O2, copies the relocations of SHF_ALLOC
## sections from the internal ones.
# RUN: ld.lld --emit-relocs -O2 %t.o -o %t.o2
# RUN: llvm-readobj -r %t.o2 | FileCheck %s
# RUN: ld.lld --emit-relocs --strip-debug %t.o -o %t.no
# RUN: llvm-readobj -r %t.no | FileCheck --check-prefix=NO %s

# CHECK:      Section {{.*}} .rela.debug_info {
# CHECK-NEXT:   R_X86_64_64 .text 0x0
# CHECK-NEXT: }

# NO:      Relocations [
# NO-NEXT: ]

foo:

.section .debug_info
.quad foo
