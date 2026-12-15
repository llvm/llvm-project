# REQUIRES: hexagon
## In an executable, General Dynamic is relaxed to Initial Exec: the GOT entry
## holds the TP offset and the call goes to a stub rather than __tls_get_addr.
# RUN: rm -rf %t && split-file %s %t && cd %t
# RUN: llvm-mc -filetype=obj -triple=hexagon a.s -o a.o
# RUN: llvm-mc -filetype=obj -triple=hexagon b.s -o b.o
# RUN: ld.lld -shared b.o -soname=b.so -o b.so

## Static, static PIE, and a dynamic executable where b is not preemptible.
# RUN: ld.lld a.o b.o -o static
# RUN: ld.lld -pie --no-dynamic-linker a.o b.o -o static-pie
# RUN: ld.lld -pie a.o b.o -o pie
# RUN: llvm-objdump -d --no-show-raw-insn static | FileCheck %s --check-prefix=DIS
# RUN: llvm-objdump -d --no-show-raw-insn static-pie | FileCheck %s --check-prefix=DIS
# RUN: llvm-readobj -r -x .got static | FileCheck %s --check-prefix=LE --implicit-check-not=__tls_get_addr
# RUN: llvm-readobj -r -x .got static-pie | FileCheck %s --check-prefix=LE --implicit-check-not=__tls_get_addr
# RUN: llvm-readobj -r -x .got pie | FileCheck %s --check-prefix=LE --implicit-check-not=__tls_get_addr

## b is defined in a shared object, so its TP offset is only known at run time.
# RUN: ld.lld a.o b.so -o dynamic
# RUN: llvm-objdump -d --no-show-raw-insn dynamic | FileCheck %s --check-prefix=DIS
# RUN: llvm-readobj -r dynamic | FileCheck %s --check-prefix=IE --implicit-check-not=__tls_get_addr

## A call that cannot reach the stub goes through a thunk.
# RUN: ld.lld -T far.t a.o b.o -o far
# RUN: llvm-objdump -d --no-show-raw-insn far | FileCheck %s --check-prefix=FAR

## The other forms of GOT relocation, relaxed or not.
# RUN: llvm-mc -filetype=obj -triple=hexagon forms.s -o forms.o
## -z now puts .got next to _GLOBAL_OFFSET_TABLE_, in range of R_HEX_GD_GOT_16.
# RUN: ld.lld -z now forms.o -o forms
# RUN: ld.lld -z now -shared forms.o -o forms.so
# RUN: llvm-objdump -d --no-show-raw-insn forms | FileCheck %s --check-prefix=FORMS-IE
# RUN: llvm-objdump -d --no-show-raw-insn forms.so | FileCheck %s --check-prefix=FORMS-GD
# RUN: llvm-readobj -x .data forms | FileCheck %s --check-prefix=DATA-IE
# RUN: llvm-readobj -x .data forms.so | FileCheck %s --check-prefix=DATA-GD

## The 16-bit forms are range checked.
# RUN: not ld.lld -shared forms.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=RANGE-GOT
# RUN: llvm-mc -filetype=obj -triple=hexagon tprel.s -o tprel.o
# RUN: not ld.lld tprel.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=RANGE-TPREL

## There is no stub if it is not used, nor with -r.
# RUN: ld.lld b.o -e 0 -o unused
# RUN: llvm-nm unused | FileCheck %s --check-prefix=NONE --allow-empty
# RUN: ld.lld -r a.o b.o -o r.o
# RUN: llvm-nm r.o | FileCheck %s --check-prefix=NONE
# NONE-NOT: __hexagon

# DIS-LABEL: <_start>:
# DIS:         call 0x[[#%x,STUB:]] <__hexagon_ie_tls_get_addr>
# DIS:         call 0x[[#STUB]] <__hexagon_ie_tls_get_addr>
# DIS:       [[#STUB]] <__hexagon_ie_tls_get_addr>:
# DIS-NEXT:    { r28 = ugp
# DIS-NEXT:      r0 = memw(r0+#0x0) }
# DIS-NEXT:    { r0 = add(r0,r28)
# DIS-NEXT:      jumpr r31 }
# DIS-NOT:   __hexagon_le_tls_get_addr

## a and b are at TP-8 and TP-4.
# LE:      Relocations [
# LE-NEXT: ]
# LE:      Hex dump of section '.got':
# LE-NEXT: 0x{{[0-9a-f]+}} f8ffffff fcffffff

# IE:      R_HEX_TPREL_32 b 0x0

# FAR-LABEL: <_start>:
# FAR:         call {{.*}} <__hexagon_thunk___hexagon_ie_tls_get_addr_from_

# FORMS-IE:       { r0 = add(r1,#-0x4) }
# FORMS-IE-NEXT:  { r0.l = #0xfffc }
# FORMS-IE-NEXT:  { r0.h = #0xffff }
# DATA-IE:        0x{{[0-9a-f]+}} fcffffff

# FORMS-GD:       { r0 = add(r1,#-0x8) }
# FORMS-GD-NEXT:  { r0.l = #0xfff8 }
# FORMS-GD-NEXT:  { r0.h = #0xffff }
# DATA-GD:        0x{{[0-9a-f]+}} f8ffffff

# RANGE-GOT: error: forms.o:(.text+0x0): relocation R_HEX_GD_GOT_16 out of range: -65548 is not in [-32768, 32767]
# RANGE-TPREL: error: tprel.o:(.text+0x0): relocation R_HEX_TPREL_16 out of range: -40000 is not in [-32768, 32767]

#--- a.s
.globl _start
_start:
  r0 = add(r1,##a@GDGOT)
  call a@GDPLT
  r0 = add(r1,##b@GDGOT)
  call b@GDPLT

.section .tdata,"awT",@progbits
.globl a
a:
  .word 1

#--- b.s
.section .tdata,"awT",@progbits
.globl b
.type b, @object
b:
  .word 2
.size b, 4

#--- far.t
SECTIONS {
  .caller 0x10000 : { a.o(.text) }
  .text 0x2000000 : { *(.text) }
}

#--- forms.s
.globl _start
_start:
  r0 = add(r1,#0)
  .reloc .-4, R_HEX_GD_GOT_16, a
  r0.l = #lo(a@GDGOT)
  r0.h = #hi(a@GDGOT)
  call a@GDPLT

.data
  .word a@GDGOT

.section .tbss,"awT",@nobits
a:
  .space 4

#--- tprel.s
.globl _start
_start:
  r0 = add(r1,#v@TPREL)

.section .tbss,"awT",@nobits
v:
  .space 40000
