## A constant added to %lo() of a symbol in a 13-bit immediate field, as in
## [%g1+%lo(sym)+8], is R_SPARC_OLO10 with the constant as its secondary addend.
## It is not part of the operand of %lo().
# RUN: llvm-mc -triple=sparcv9 -show-encoding %s | FileCheck %s --check-prefix=ASM
# RUN: llvm-mc -triple=sparcv9 -filetype=obj %s -o %t
# RUN: llvm-readelf -r %t | FileCheck %s --check-prefix=RELOC
# RUN: llvm-objdump -d --no-show-raw-insn %t | FileCheck %s --check-prefix=OBJ

# RUN: not llvm-mc -triple=sparcv9 %s --defsym ERR=1 -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR --implicit-check-not=error:
# RUN: not llvm-mc -triple=sparc %s --defsym ERR32=1 -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR32 --implicit-check-not=error:
# RUN: not llvm-mc -triple=sparcv9 --position-independent %s --defsym ERR32=1 -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR32 --implicit-check-not=error:
# RUN: not llvm-mc -triple=sparcv9 -filetype=obj %s --defsym ERROBJ=1 -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERROBJ --implicit-check-not=error:

## The Info column holds the symbol index, the secondary addend and the type.
# RELOC:      Relocation section '.rela.text'
# RELOC:      0000000000000000 {{[0-9a-f]+}}00000821 R_SPARC_OLO10 {{.*}} sym + 0 + 8{{$}}
# RELOC-NEXT: 0000000000000004 {{[0-9a-f]+}}00000821 R_SPARC_OLO10 {{.*}} sym + 0 + 8{{$}}
# RELOC-NEXT: 0000000000000008 {{[0-9a-f]+}}fffff821 R_SPARC_OLO10 {{.*}} sym + 0 + fffffffffffffff8{{$}}
# RELOC-NEXT: 000000000000000c {{[0-9a-f]+}}00000821 R_SPARC_OLO10 {{.*}} sym + 4 + 8{{$}}
# RELOC-NEXT: 0000000000000010 {{[0-9a-f]+}}00000421 R_SPARC_OLO10 {{.*}} sym + 0 + 4{{$}}
# RELOC-NEXT: 0000000000000014 {{[0-9a-f]+}}00000821 R_SPARC_OLO10 {{.*}} sym + 0 + 8{{$}}
# RELOC-NEXT: 0000000000000018 {{[0-9a-f]+}}fffff821 R_SPARC_OLO10 {{.*}} sym + 0 + fffffffffffffff8{{$}}
# RELOC-NEXT: 000000000000001c {{[0-9a-f]+}}0000000c R_SPARC_LO10 {{.*}} sym + 0
# RELOC-NEXT: 0000000000000024 {{[0-9a-f]+}}0000000b R_SPARC_13 {{.*}} sym + 3fc

.ifndef ERR32
# ASM:      ld [%g1+%lo(sym)+8], %g2                ! encoding: [0xc4,0x00,0b011AAAAA,A]
# ASM-NEXT:   ! fixup A - offset: 0, value: %lo(sym)+8, relocation type: 33
# ASM-NEXT: or %g1, %lo(sym)+8, %g1                 ! encoding: [0x82,0x10,0b011AAAAA,A]
# ASM-NEXT:   ! fixup A - offset: 0, value: %lo(sym)+8, relocation type: 33
# ASM-NEXT: ld [%g1+%lo(sym)-8], %g2                ! encoding: [0xc4,0x00,0b011AAAAA,A]
# ASM-NEXT:   ! fixup A - offset: 0, value: %lo(sym)-8, relocation type: 33
# ASM-NEXT: ld [%g1+%lo(sym+4)+8], %g2              ! encoding: [0xc4,0x00,0b011AAAAA,A]
# ASM-NEXT:   ! fixup A - offset: 0, value: %lo(sym+4)+8, relocation type: 33
# ASM-NEXT: or %g1, %lo(sym)+4, %g1                 ! encoding: [0x82,0x10,0b011AAAAA,A]
# ASM-NEXT:   ! fixup A - offset: 0, value: %lo(sym)+4, relocation type: 33
ld [%g1+%lo(sym)+8], %g2
or %g1, %lo(sym)+8, %g1
ld [%g1+%lo(sym)-8], %g2
ld [%g1+%lo(sym+4)+8], %g2
or %g1, %lo(sym)+8-4, %g1

## [imm+reg]. Without a constant, %lo() stays R_SPARC_LO10.
# ASM:      ld [%g1+%lo(sym)+8], %g2                ! encoding: [0xc4,0x00,0b011AAAAA,A]
# ASM-NEXT:   ! fixup A - offset: 0, value: %lo(sym)+8, relocation type: 33
# ASM-NEXT: ld [%i0+%lo(sym)-8], %g2                ! encoding: [0xc4,0x06,0b001AAAAA,A]
# ASM-NEXT:   ! fixup A - offset: 0, value: %lo(sym)-8, relocation type: 33
# ASM-NEXT: ld [%g1+%lo(sym)], %g2                  ! encoding: [0xc4,0x00,0b011000AA,A]
# ASM-NEXT:   ! fixup A - offset: 0, value: %lo(sym), relocation type: 12
ld [%lo(sym)+8+%g1], %g2
ld [%lo(sym)-8+%i0], %g2
ld [%lo(sym)+%g1], %g2

## %lo() of a constant is applied to the constant, and the rest is added.
# OBJ:      20: or %g1, 0x404, %g1
# OBJ-NEXT: 24: or %g1, 0x0, %g1
# OBJ-NEXT: 28: sethi 0x48d16, %g1
# OBJ-NEXT: 2c: ld [%g1+0x400], %g2
or %g1, %lo(0x123453fc)+8, %g1
or %g1, %lo(0x123453fc)+sym, %g1
sethi %hi(0x12345678)+1, %g1
ld [%lo(0x3fc)+4+%g1], %g2

## An operand known only after layout is resolved here. The low 10 bits of
## .Lend-.Lbegin, 4, plus the constant must fit the 13-bit field.
# OBJ-NEXT: 30: or %g1, 0xc, %g1
# OBJ-NEXT: 34: or %g1, 0xfff, %g1
# OBJ-NEXT: 38: or %g1, -0x1000, %g1
or %g1, %lo(.Lend-.Lbegin)+8, %g1
or %g1, %lo(.Lend-.Lbegin)+4091, %g1
or %g1, %lo(.Lend-.Lbegin)-4100, %g1
.Lbegin:
nop
.Lend:
.endif

.ifdef ERR
# ERR: :[[#@LINE+1]]:9: error: cannot do arithmetic involving %hi() of a relocatable symbol
or %g1, %hi(sym)+8, %g1
# ERR: :[[#@LINE+1]]:7: error: cannot do arithmetic involving %hi() of a relocatable symbol
sethi %hi(sym)+8, %g1
# ERR: :[[#@LINE+1]]:9: error: cannot do arithmetic involving %h44() of a relocatable symbol
or %g1, %h44(sym)-4, %g1
# ERR: :[[#@LINE+1]]:18: error: cannot add a non-constant expression to %lo()
or %g1, %lo(sym)+other, %g1
# ERR: :[[#@LINE+1]]:18: error: secondary addend of %lo() out of range
or %g1, %lo(sym)+0x1000000, %g1
.endif

## R_SPARC_OLO10 is only for 64-bit code that is not PIC.
.ifdef ERR32
# ERR32: :[[#@LINE+1]]:9: error: cannot do arithmetic involving %lo() of a relocatable symbol
or %g1, %lo(sym)+8, %g1
.endif

.ifdef ERROBJ
# ERROBJ: :[[#@LINE+1]]:7: error: cannot do arithmetic involving %lo() of a relocatable symbol in this field
sethi %lo(sym)+8, %g1
# ERROBJ: :[[#@LINE+1]]:13: error: cannot do arithmetic involving %lo() of a relocatable symbol in this field
movne %icc, %lo(sym)+8, %g1
# ERROBJ: :[[#@LINE+1]]:12: error: cannot do arithmetic involving %lo() of a relocatable symbol in this field
movrz %g1, %lo(sym)+8, %g2
# ERROBJ: :[[#@LINE+1]]:4: error: cannot do arithmetic involving %lo() of a relocatable symbol in this field
ta %lo(sym)+8
# ERROBJ: :[[#@LINE+1]]:9: error: fixup value out of range
or %g1, %lo(.Lend2-.Lbegin2)+4092, %g1
# ERROBJ: :[[#@LINE+1]]:9: error: fixup value out of range
or %g1, %lo(.Lend2-.Lbegin2)-4101, %g1
.Lbegin2:
nop
.Lend2:
.endif
