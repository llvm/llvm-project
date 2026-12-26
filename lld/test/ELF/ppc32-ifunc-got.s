# REQUIRES: ppc
## R_PPC_GOT16 is relative to .got. If the symbol is a non-preemptible ifunc,
## create a .got entry with the address of its PLT entry.

# RUN: llvm-mc -filetype=obj -triple=powerpc %s -o %t.o
# RUN: ld.lld -pie %t.o -o %t
# RUN: llvm-readobj -r %t | FileCheck %s --check-prefix=PIE-REL
# RUN: llvm-readelf -s %t | FileCheck %s --check-prefix=PIE-SYM
# RUN: llvm-objdump -d --no-show-raw-insn %t | FileCheck %s

# RUN: ld.lld %t.o -o %t.nopie
# RUN: llvm-readelf -s -x .got %t.nopie | FileCheck %s --check-prefix=NOPIE
# RUN: llvm-objdump -d --no-show-raw-insn %t.nopie | FileCheck %s

# RUN: ld.lld -shared %t.o -o %t.so
# RUN: llvm-readobj -r %t.so | FileCheck %s --check-prefix=SHARED

# PIE-REL:      .rela.dyn {
# PIE-REL-NEXT:   0x2022C R_PPC_RELATIVE - 0x10190
# PIE-REL-NEXT:   0x30230 R_PPC_IRELATIVE - 0x10188
# PIE-REL-NEXT: }

# PIE-SYM: 00010190 0 FUNC GLOBAL DEFAULT {{.*}} func

# NOPIE:      10010128 0 FUNC GLOBAL DEFAULT {{.*}} func
# NOPIE:      Hex dump of section '.got':
# NOPIE-NEXT: 0x10020138 00000000 00000000 00000000 10010128

# SHARED:      .rela.dyn {
# SHARED-NEXT:   0x2020C R_PPC_GLOB_DAT func 0x0
# SHARED-NEXT: }

## &.got[3] - _GLOBAL_OFFSET_TABLE_ = 12
# CHECK:      <_start>:
# CHECK-NEXT:   lwz 3, 12(30)

.globl func
.type func, @gnu_indirect_function
func:
  blr

.globl _start
_start:
  lwz 3, func@got(30)
