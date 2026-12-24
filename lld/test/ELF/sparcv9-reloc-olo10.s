# REQUIRES: sparc
## R_SPARC_OLO10 holds a secondary addend in the upper 24 bits of the type
## field. The result is the low 10 bits of S + A plus that secondary addend,
## which must fit in a signed 13-bit field.

# RUN: llvm-mc -filetype=obj -triple=sparcv9 %s -o %t1.o
# RUN: ld.lld %t1.o --defsym=x=0x12345678 -o %t1
# RUN: llvm-objdump -d --no-show-raw-insn --no-print-imm-hex %t1 | FileCheck %s

## The low 10 bits of x + 0x10 are 648, plus 8.
## The low 10 bits of x are 632, minus 8.
## No secondary addend.
## x + 0x187 and x + 0x188 have the low 10 bits 1023 and 0, at the two ends of
## the field with secondary addends of 3072 and -4096.
# CHECK:      or %g1, 656, %g1
# CHECK-NEXT: ld [%g1+624], %g2
# CHECK-NEXT: or %g1, 632, %g1
# CHECK-NEXT: or %g1, 4095, %g1
# CHECK-NEXT: or %g1, -4096, %g1

## -r and --emit-relocs keep the secondary addend in the type field.
# RUN: ld.lld -r %t1.o -o %t1.ro
# RUN: llvm-readelf -r %t1.ro | FileCheck %s --check-prefix=REL
# RUN: ld.lld %t1.o --defsym=x=0x12345678 --emit-relocs -o %t1.er
# RUN: llvm-readelf -r %t1.er | FileCheck %s --check-prefix=REL

# REL:      Relocation section '.rela.text' at offset {{.*}} contains 5 entries:
# REL-NEXT: Offset
# REL-NEXT: 00000821 R_SPARC_OLO10 {{.*}} x + 10
# REL-NEXT: fffff821 R_SPARC_OLO10 {{.*}} x + 0
# REL-NEXT: 00000021 R_SPARC_OLO10 {{.*}} x + 0
# REL-NEXT: 000c0021 R_SPARC_OLO10 {{.*}} x + 187
# REL-NEXT: fff00021 R_SPARC_OLO10 {{.*}} x + 188

## Secondary addends of 3073 and -4097 at the two ends of the field are out of
## range.
# RUN: llvm-mc -filetype=obj -triple=sparcv9 --defsym ERR=1 %s -o %t2.o
# RUN: not ld.lld --threads=1 %t2.o --defsym=x=0x12345678 -o /dev/null 2>&1 | \
# RUN:   FileCheck %s --check-prefix=ERR --implicit-check-not=error:

# ERR: error: {{.*}}:(.text+0x0): relocation R_SPARC_OLO10 out of range: 4096 is not in [-4096, 4095]; references 'x'
# ERR: error: {{.*}}:(.text+0x4): relocation R_SPARC_OLO10 out of range: -4097 is not in [-4096, 4095]; references 'x'

.ifndef ERR
or %g1, %lo(x+0x10)+8, %g1
ld [%g1+%lo(x)-8], %g2
or %g1, %lo(x)+0, %g1
or %g1, %lo(x+0x187)+3072, %g1
or %g1, %lo(x+0x188)-4096, %g1
.else
or %g1, %lo(x+0x187)+3073, %g1
or %g1, %lo(x+0x188)-4097, %g1
.endif
