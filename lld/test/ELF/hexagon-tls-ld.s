# REQUIRES: hexagon
## Local Dynamic, which is relaxed to Local Exec in an executable.
# RUN: rm -rf %t && split-file %s %t && cd %t
# RUN: llvm-mc -filetype=obj -triple=hexagon a.s -o a.o
# RUN: ld.lld a.o -o exe
# RUN: ld.lld -pie a.o -o pie
# RUN: ld.lld -z now -shared a.o -o so
# RUN: llvm-objdump -d --no-show-raw-insn exe | FileCheck %s --check-prefix=LE --implicit-check-not=__hexagon_ie
# RUN: llvm-objdump -d --no-show-raw-insn pie | FileCheck %s --check-prefix=LE --implicit-check-not=__hexagon_ie
# RUN: llvm-objdump -d --no-show-raw-insn so | FileCheck %s --check-prefix=LD --implicit-check-not=__hexagon_

## An executable needs neither the module index in the GOT nor __tls_get_addr.
# RUN: llvm-readelf -S -r -x .data -x .nonalloc exe | FileCheck %s --check-prefix=LE-DATA --implicit-check-not='{{ \.got }}' --implicit-check-not=R_HEX
# RUN: llvm-readelf -S -r -x .data -x .nonalloc pie | FileCheck %s --check-prefix=LE-DATA --implicit-check-not='{{ \.got }}' --implicit-check-not=R_HEX
# RUN: llvm-readelf -S -r -x .data -x .nonalloc so | FileCheck %s --check-prefix=LD-DATA

## A call that cannot reach the stub goes through a thunk. The extended forms
## reach it directly.
# RUN: llvm-mc -filetype=obj -triple=hexagon far.s -o far.o
# RUN: ld.lld -T far.t far.o -o far
# RUN: ld.lld -pie -T far.t far.o -o far-pie
# RUN: llvm-objdump -d --no-show-raw-insn far | FileCheck %s --check-prefix=FAR
# RUN: llvm-objdump -d --no-show-raw-insn far-pie | FileCheck %s --check-prefix=FAR-PIE

## The 16-bit forms are range checked. In an executable, R_HEX_LD_GOT_16 is not,
## as the stub ignores the value.
# RUN: llvm-mc -filetype=obj -triple=hexagon dtprel.s -o dtprel.o
# RUN: not ld.lld dtprel.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=RANGE-DTPREL
# RUN: ld.lld -shared dtprel.o -o /dev/null
# RUN: llvm-mc -filetype=obj -triple=hexagon got.s -o got.o
# RUN: not ld.lld -shared got.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=RANGE-GOT
# RUN: ld.lld got.o -o /dev/null

# RANGE-DTPREL: error: dtprel.o:(.text+0x0): relocation R_HEX_DTPREL_16 out of range: -40000 is not in [-32768, 32767]
# RANGE-GOT:    error: got.o:(.text+0x0): relocation R_HEX_LD_GOT_16 out of range: {{-[0-9]+}} is not in [-32768, 32767]

# LE-LABEL: <_start>:
# LE:         call {{.*}} <__hexagon_le_tls_get_addr>
## v is at TP-8, and w at TP-4.
# LE-NEXT:  { immext(#0xffffffc0)
# LE-NEXT:    r0 = add(r1,##-0x8) }
# LE-NEXT:  { immext(#0xffffffc0)
# LE-NEXT:    r0 = memw(r1+##-0x8) }
# LE-NEXT:  { r0.l = #0xfff8 }
# LE-NEXT:  { r0.h = #0xffff }
# LE-NEXT:  { r0 = add(r1,#-0x8) }
# LE:       <__hexagon_le_tls_get_addr>:
# LE-NEXT:    { r0 = ugp
# LE-NEXT:      jumpr r31 }

## The module index is at _GLOBAL_OFFSET_TABLE_-8, and v at DTPREL 4.
# LD-LABEL: <_start>:
# LD-NEXT:  { immext(#0xffffffc0)
# LD-NEXT:    r0 = add(r1,##-0x8) }
# LD-NEXT:  { immext(#0xffffffc0)
# LD-NEXT:    r0 = memw(r1+##-0x8) }
# LD-NEXT:  { r0.l = #0xfff8 }
# LD-NEXT:  { r0.h = #0xffff }
# LD-NEXT:  { r0 = add(r1,#-0x8) }
# LD-NEXT:  { call {{.*}} }
# LD-NEXT:  { immext(#0x0)
# LD-NEXT:    r0 = add(r1,##0x4) }
# LD-NEXT:  { immext(#0x0)
# LD-NEXT:    r0 = memw(r1+##0x4) }
# LD-NEXT:  { r0.l = #0x4 }
# LD-NEXT:  { r0.h = #0x0 }
# LD-NEXT:  { r0 = add(r1,#0x4) }

## v@LDGOT is only meaningful in the shared object. w is at DTPREL 8, TP-4.
# LE-DATA:      Hex dump of section '.data':
# LE-DATA-NEXT: 0x{{[0-9a-f]+}} {{[0-9a-f]+}} fcffffff
## A non-alloc section keeps the offset in the TLS block.
# LE-DATA:      Hex dump of section '.nonalloc':
# LE-DATA-NEXT: 0x00000000 08000000

# LD-DATA:      R_HEX_DTPMOD_32
# LD-DATA:      R_HEX_JMP_SLOT {{.*}} __tls_get_addr
# LD-DATA:      Hex dump of section '.data':
# LD-DATA-NEXT: 0x{{[0-9a-f]+}} f8ffffff 08000000
# LD-DATA:      Hex dump of section '.nonalloc':
# LD-DATA-NEXT: 0x00000000 08000000

# FAR-LABEL: <_start>:
# FAR-NEXT:  { call {{.*}} <__hexagon_thunk___hexagon_le_tls_get_addr_from_{{.*}}> }
# FAR-NEXT:  { immext(#0x1feffc0)
# FAR-NEXT:    call 0x2000000 <__hexagon_le_tls_get_addr> }
# FAR:       <__hexagon_thunk___hexagon_le_tls_get_addr_from_{{.*}}>:
# FAR-NEXT:  { immext(#0x1feffc0)
# FAR-NEXT:    jump 0x2000000 <__hexagon_le_tls_get_addr> }

# FAR-PIE-LABEL: <_start>:
# FAR-PIE-NEXT:  { call {{.*}} <__hexagon_thunk___hexagon_le_tls_get_addr_from_{{.*}}> }
# FAR-PIE-NEXT:  { immext(#0x1feffc0)
# FAR-PIE-NEXT:    call 0x2000000 <__hexagon_le_tls_get_addr> }
# FAR-PIE:       <__hexagon_thunk___hexagon_le_tls_get_addr_from_{{.*}}>:
# FAR-PIE-NEXT:  { immext(#0x1feffc0)
# FAR-PIE-NEXT:    r14 = add(pc,##0x1fefff4) }
# FAR-PIE-NEXT:  { jumpr r14 }

#--- a.s
.globl _start
_start:
  r0 = add(r1,##v@LDGOT)
  r0 = memw(r1+##v@LDGOT)
  r0.l = #lo(v@LDGOT)
  r0.h = #hi(v@LDGOT)
  r0 = add(r1,#0)
  .reloc .-4, R_HEX_LD_GOT_16, v
  call v@LDPLT
  r0 = add(r1,##v@DTPREL)
  r0 = memw(r1+##v@DTPREL)
  r0.l = #lo(v@DTPREL)
  r0.h = #hi(v@DTPREL)
  r0 = add(r1,#v@DTPREL)

.data
  .word v@LDGOT
  .word w@DTPREL

.section .nonalloc,""
  .word w@DTPREL

.section .tbss,"awT",@nobits
pad:
  .space 4
v:
  .space 4
w:
  .space 4

#--- dtprel.s
.globl _start
_start:
  r0 = add(r1,#v@DTPREL)

.section .tbss,"awT",@nobits
v:
  .space 40000

#--- got.s
.globl _start
_start:
  r0 = add(r1,#0)
  .reloc .-4, R_HEX_LD_GOT_16, v

.section .tbss,"awT",@nobits
v:
  .space 40000

#--- far.s
.globl _start
_start:
  call v@LDPLT
  call ##v@LDPLT

.section .tbss,"awT",@nobits
v:
  .space 4

#--- far.t
SECTIONS {
  .caller 0x10000 : { far.o(.text) }
  .text 0x2000000 : { *(.text) }
}
