## Names of local functions may not be unique after linking, so their probes are
## encoded against a relocated function address, in a sentinel probe. Probes of
## global functions are encoded against the function name.

# RUN: llvm-mc -triple=x86_64 -filetype=obj %s -o %t.o
# RUN: llvm-readobj -r -x .pseudo_probe %t.o | FileCheck %s
# RUN: llvm-mc -triple=aarch64 -filetype=obj %s -o %t.aarch64.o
# RUN: llvm-readobj -r %t.aarch64.o | FileCheck %s --check-prefix=AARCH64
## There is no 8-byte relocation on 32-bit targets.
# RUN: llvm-mc -triple=i386 -filetype=obj %s -o %t.i386.o
# RUN: llvm-readobj -r %t.i386.o | FileCheck %s --check-prefix=NORELOC
# RUN: llvm-mc -triple=x86_64-linux-gnux32 -filetype=obj %s -o %t.x32.o
# RUN: llvm-readobj -r %t.x32.o | FileCheck %s --check-prefix=NORELOC

# CHECK:      Section ({{.*}}) .rela.pseudo_probe {
# CHECK-NEXT:   0x19 R_X86_64_64 .text 0x4
# CHECK-NEXT: }
# CHECK:      Hex dump of section '.pseudo_probe':
## global: one probe, with an offset. local: a sentinel probe with attributes
## Sentinel | HasAddress (0x30) and an address, and one probe with an offset.
# CHECK-NEXT: 0x00000000 9c70933a ff6b2a6d 01000180 00f5ddaf
# CHECK-NEXT: 0x00000010 0ca79295 78020000 30000000 00000000
# CHECK-NEXT: 0x00000020 00018000

# AARCH64:    R_AARCH64_ABS64 .text 0x4
# NORELOC-NOT: R_

.text
.globl global
.type global,@function
global:
  .pseudoprobe 7866218443099566236 1 0 0 global
  .long 0
.type local,@function
local:
  .pseudoprobe 8689012302251286005 1 0 0 local
  .long 0
