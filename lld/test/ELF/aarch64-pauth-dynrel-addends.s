# REQUIRES: aarch64
## Verify AArch64 PAuth ABI dynamic-relocation addend handling under
## --apply-dynamic-relocs (RELA) and -z rel (REL).
##
## Per pauthabielf64, bits [63:32] of the relocated place hold the signing
## schema and bits [31:0] are reserved for implicit addends (SHT_AARCH64_AUTH_RELR
## or SHT_REL) and must be 0 when not used for an implicit addend (such as in
## SHT_RELA, even with --apply-dynamic-relocs).

# RUN: rm -rf %t && split-file %s %t && cd %t

# RUN: llvm-mc -filetype=obj -triple=aarch64 %p/Inputs/shared2.s -o shared.o
# RUN: ld.lld -shared shared.o -soname=so -o shared.so

# RUN: llvm-mc -filetype=obj -triple=aarch64 -mattr=+pauth rela.s -o rela.o
# RUN: ld.lld -pie --apply-dynamic-relocs --check-dynamic-relocations rela.o shared.so -o rela
# RUN: llvm-readelf -r -x .test -x .got rela | FileCheck %s --check-prefix=RELA

## Also verify that --apply-dynamic-relocs works with -z pack-relative-relocs:
## 32-bit even-aligned entries use .relr.auth.dyn (implicit 32-bit addend),
## while >32-bit overflows and odd-offset entries stay in .rela.dyn with bits
## [31:0] == 0.
# RUN: ld.lld -pie --apply-dynamic-relocs --check-dynamic-relocations -z pack-relative-relocs rela.o shared.so -o rela-relr
# RUN: llvm-readelf -r -x .test -x .got rela-relr | FileCheck %s --check-prefix=RELA-RELR

# RELA:      Relocation section '.rela.dyn' at offset {{.*}} contains 12 entries:
# RELA-NEXT:     Offset             Info             Type                    Symbol's Value  Symbol's Name + Addend
# RELA-NEXT: {{0*}}[[#%x,TEST:]]  {{.*}} R_AARCH64_RELATIVE                {{[0-9a-f]+}}
# RELA-NEXT: {{0*}}[[#%x,GOT_LOCAL:]] {{.*}} R_AARCH64_AUTH_RELATIVE       {{[0-9a-f]+}}
# RELA-NEXT: {{0*}}[[#GOT_LOCAL + 8]]  {{.*}} R_AARCH64_AUTH_TLSDESC       0
# RELA-NEXT: {{0*}}[[#GOT_LOCAL + 24]] {{.*}} R_AARCH64_AUTH_TLSDESC       8
# RELA-NEXT: {{0*}}[[#TEST + 8]]  {{.*}} R_AARCH64_AUTH_RELATIVE           1
# RELA-NEXT: {{0*}}[[#TEST + 16]] {{.*}} R_AARCH64_AUTH_RELATIVE           fffffffffffffffd
# RELA-NEXT: {{0*}}[[#TEST + 24]] {{.*}} R_AARCH64_AUTH_RELATIVE           123456789a
# RELA-NEXT: {{0*}}[[#TEST + 32]] {{.*}} R_AARCH64_AUTH_RELATIVE           ffffffedcba98766
# RELA-NEXT: {{0*}}[[#TEST + 57]] {{.*}} R_AARCH64_AUTH_RELATIVE           4
# RELA-NEXT: {{0*}}[[#GOT_LOCAL - 8]] {{.*}} R_AARCH64_AUTH_GLOB_DAT 0000000000000000 bar2 + 0
# RELA-NEXT: {{0*}}[[#TEST + 40]] {{.*}} R_AARCH64_AUTH_ABS64   0000000000000000 zed2 + 1111
# RELA-NEXT: {{0*}}[[#TEST + 48]] {{.*}} R_AARCH64_AUTH_ABS64   0000000000000000 zed2 + 123456789a

## All signed GOT and signed TLSDESC entries keep bits [31:0] == 0 in RELA.
# RELA:      Hex dump of section '.got':
# RELA-NEXT: 0x{{0*}}[[#GOT_LOCAL - 8]]  00000000 00000080 00000000 00000080
# RELA-NEXT: 0x{{0*}}[[#GOT_LOCAL + 8]]  00000000 00000080 00000000 000000a0
# RELA-NEXT: 0x{{0*}}[[#GOT_LOCAL + 24]] 00000000 00000080 00000000 000000a0

## Non-AUTH R_AARCH64_RELATIVE at .test+0 gets its addend written, while all
## R_AARCH64_AUTH_* entries in .rela.dyn keep bits [31:0] == 0.
# RELA:      Hex dump of section '.test':
# RELA-NEXT: 0x{{0*}}[[#TEST]]      {{[0-9a-f]*[1-9a-f][0-9a-f]*}} 00000000 00000000 2a000020
# RELA-NEXT: 0x{{0*}}[[#TEST + 16]] 00000000 2c000080 00000000 2e000020
# RELA-NEXT: 0x{{0*}}[[#TEST + 32]] 00000000 2f000020 00000000 31000020
# RELA-NEXT: 0x{{0*}}[[#TEST + 48]] 00000000 32000020 77000000 00330000
# RELA-NEXT: 0x{{0*}}[[#TEST + 64]] 20

# RELA-RELR:      Relocation section '.rela.dyn' at offset {{.*}} contains 9 entries:
# RELA-RELR-NEXT:     Offset             Info             Type                    Symbol's Value  Symbol's Name + Addend
# RELA-RELR-NEXT: {{0*}}[[#%x,GOT_LOCAL:]] {{.*}} R_AARCH64_AUTH_RELATIVE       {{[0-9a-f]+}}
# RELA-RELR-NEXT: {{0*}}[[#GOT_LOCAL + 8]]  {{.*}} R_AARCH64_AUTH_TLSDESC       0
# RELA-RELR-NEXT: {{0*}}[[#GOT_LOCAL + 24]] {{.*}} R_AARCH64_AUTH_TLSDESC       8
# RELA-RELR-NEXT: {{0*}}[[#%x,TEST24:]] {{.*}} R_AARCH64_AUTH_RELATIVE          123456789a
# RELA-RELR-NEXT: {{0*}}[[#TEST24 + 8]]  {{.*}} R_AARCH64_AUTH_RELATIVE         ffffffedcba98766
# RELA-RELR-NEXT: {{0*}}[[#TEST24 + 33]] {{.*}} R_AARCH64_AUTH_RELATIVE         4
# RELA-RELR-NEXT: {{0*}}[[#GOT_LOCAL - 8]] {{.*}} R_AARCH64_AUTH_GLOB_DAT 0000000000000000 bar2 + 0
# RELA-RELR-NEXT: {{0*}}[[#TEST24 + 16]] {{.*}} R_AARCH64_AUTH_ABS64   0000000000000000 zed2 + 1111
# RELA-RELR-NEXT: {{0*}}[[#TEST24 + 24]] {{.*}} R_AARCH64_AUTH_ABS64   0000000000000000 zed2 + 123456789a

# RELA-RELR:      Relocation section '.relr.auth.dyn' at offset {{.*}} contains 2 entries:
# RELA-RELR:      Hex dump of section '.got':
# RELA-RELR-NEXT: 0x{{0*}}[[#GOT_LOCAL - 8]]  00000000 00000080 00000000 00000080
# RELA-RELR-NEXT: 0x{{0*}}[[#GOT_LOCAL + 8]]  00000000 00000080 00000000 000000a0
# RELA-RELR-NEXT: 0x{{0*}}[[#GOT_LOCAL + 24]] 00000000 00000080 00000000 000000a0

# RELA-RELR:      Hex dump of section '.test':
## .test+0 (R_AARCH64_RELATIVE in .relr.dyn), .test+8 (+1 in .relr.auth.dyn),
## .test+16 (-3 in .relr.auth.dyn), .test+24..+57 (in .rela.dyn with bits [31:0] == 0).
# RELA-RELR-NEXT: 0x{{0*}}[[#TEST24 - 24]] {{[0-9a-f]*[1-9a-f][0-9a-f]*}} 00000000 01000000 2a000020
# RELA-RELR-NEXT: 0x{{0*}}[[#TEST24 - 8]]  fdffffff 2c000080 00000000 2e000020
# RELA-RELR-NEXT: 0x{{0*}}[[#TEST24 + 8]]  00000000 2f000020 00000000 31000020
# RELA-RELR-NEXT: 0x{{0*}}[[#TEST24 + 24]] 00000000 32000020 77000000 00330000
# RELA-RELR-NEXT: 0x{{0*}}[[#TEST24 + 40]] 20

## Test -z rel (little-endian): signed 32-bit implicit addends are written into
## bits [31:0] while preserving signing schemas in bits [63:32].
# RUN: llvm-mc -filetype=obj -triple=aarch64 -mattr=+pauth rel.s -o rel.o
# RUN: ld.lld -pie -z rel --check-dynamic-relocations rel.o shared.so -o rel
# RUN: llvm-readelf -r -x .got -x .test rel | FileCheck %s --check-prefix=REL

# REL:      Relocation section '.rel.dyn' at offset {{.*}} contains 12 entries:
# REL-NEXT:     Offset             Info             Type                    Symbol's Value  Symbol's Name
# REL-NEXT: {{0*}}[[#%x,GOT_LOCAL:]] {{.*}} R_AARCH64_AUTH_RELATIVE
# REL-NEXT: {{0*}}[[#GOT_LOCAL + 8]]  {{.*}} R_AARCH64_AUTH_TLSDESC
# REL-NEXT: {{0*}}[[#GOT_LOCAL + 24]] {{.*}} R_AARCH64_AUTH_TLSDESC
# REL-NEXT: {{0*}}[[#%x,TEST:]]  {{.*}} R_AARCH64_AUTH_RELATIVE
# REL-NEXT: {{0*}}[[#TEST + 8]]  {{.*}} R_AARCH64_AUTH_RELATIVE
# REL-NEXT: {{0*}}[[#TEST + 16]] {{.*}} R_AARCH64_AUTH_RELATIVE
# REL-NEXT: {{0*}}[[#TEST + 24]] {{.*}} R_AARCH64_AUTH_RELATIVE
# REL-NEXT: {{0*}}[[#TEST + 57]] {{.*}} R_AARCH64_AUTH_RELATIVE
# REL-NEXT: {{0*}}[[#GOT_LOCAL - 8]] {{.*}} R_AARCH64_AUTH_GLOB_DAT 0000000000000000 bar2
# REL-NEXT: {{0*}}[[#TEST + 48]] {{.*}} R_AARCH64_AUTH_ABS64   0000000000000000 bar2
# REL-NEXT: {{0*}}[[#TEST + 32]] {{.*}} R_AARCH64_AUTH_ABS64   0000000000000000 zed2
# REL-NEXT: {{0*}}[[#TEST + 40]] {{.*}} R_AARCH64_AUTH_ABS64   0000000000000000 zed2

# REL:      Hex dump of section '.got':
# REL-NEXT: 0x{{0*}}[[#GOT_LOCAL - 8]]  00000000 00000080 {{[0-9a-f]*[1-9a-f][0-9a-f]*}} 00000080
# REL-NEXT: 0x{{0*}}[[#GOT_LOCAL + 8]]  00000000 00000080 00000000 000000a0
# REL-NEXT: 0x{{0*}}[[#GOT_LOCAL + 24]] 00000000 00000080 08000000 000000a0

# REL:      Hex dump of section '.test':
# REL-NEXT: 0x{{0*}}[[#TEST]]      01000000 2a000020 fdffffff 2c000080
# REL-NEXT: 0x{{0*}}[[#TEST + 16]] ffffff7f 2d000020 00000080 2e000020
# REL-NEXT: 0x{{0*}}[[#TEST + 32]] 11110000 31000020 fcffffff 32000020
# REL-NEXT: 0x{{0*}}[[#TEST + 48]] 00000000 33000000 77040000 00340000
# REL-NEXT: 0x{{0*}}[[#TEST + 64]] 20

## Test -z rel combined with -z pack-relative-relocs (little-endian).
# RUN: ld.lld -pie -z rel -z pack-relative-relocs --check-dynamic-relocations rel.o shared.so -o rel-relr
# RUN: llvm-readelf -r -x .got -x .test rel-relr | FileCheck %s --check-prefix=REL-RELR

# REL-RELR:      Relocation section '.rel.dyn' at offset {{.*}} contains 8 entries:
# REL-RELR-NEXT:     Offset             Info             Type                    Symbol's Value  Symbol's Name
# REL-RELR-NEXT: {{0*}}[[#%x,GOT_LOCAL:]] {{.*}} R_AARCH64_AUTH_RELATIVE
# REL-RELR-NEXT: {{0*}}[[#GOT_LOCAL + 8]]  {{.*}} R_AARCH64_AUTH_TLSDESC
# REL-RELR-NEXT: {{0*}}[[#GOT_LOCAL + 24]] {{.*}} R_AARCH64_AUTH_TLSDESC
# REL-RELR-NEXT: {{0*}}[[#%x,TEST57:]] {{.*}} R_AARCH64_AUTH_RELATIVE
# REL-RELR-NEXT: {{0*}}[[#GOT_LOCAL - 8]] {{.*}} R_AARCH64_AUTH_GLOB_DAT 0000000000000000 bar2
# REL-RELR-NEXT: {{0*}}[[#TEST57 - 9]] {{.*}} R_AARCH64_AUTH_ABS64   0000000000000000 bar2
# REL-RELR-NEXT: {{0*}}[[#TEST57 - 25]] {{.*}} R_AARCH64_AUTH_ABS64   0000000000000000 zed2
# REL-RELR-NEXT: {{0*}}[[#TEST57 - 17]] {{.*}} R_AARCH64_AUTH_ABS64   0000000000000000 zed2
# REL-RELR:      Relocation section '.relr.auth.dyn' at offset {{.*}} contains 4 entries:
# REL-RELR:      Hex dump of section '.got':
# REL-RELR-NEXT: 0x{{0*}}[[#GOT_LOCAL - 8]]  00000000 00000080 {{[0-9a-f]*[1-9a-f][0-9a-f]*}} 00000080
# REL-RELR-NEXT: 0x{{0*}}[[#GOT_LOCAL + 8]]  00000000 00000080 00000000 000000a0
# REL-RELR-NEXT: 0x{{0*}}[[#GOT_LOCAL + 24]] 00000000 00000080 08000000 000000a0
# REL-RELR:      Hex dump of section '.test':
# REL-RELR-NEXT: 0x{{0*}}[[#TEST57 - 57]] 01000000 2a000020 fdffffff 2c000080
# REL-RELR-NEXT: 0x{{0*}}[[#TEST57 - 41]] ffffff7f 2d000020 00000080 2e000020
# REL-RELR-NEXT: 0x{{0*}}[[#TEST57 - 25]] 11110000 31000020 fcffffff 32000020
# REL-RELR-NEXT: 0x{{0*}}[[#TEST57 - 9]]  00000000 33000000 77040000 00340000
# REL-RELR-NEXT: 0x{{0*}}[[#TEST57 + 7]]  20

## Test big-endian (aarch64_be) for --apply-dynamic-relocs, -z rel, and
## -z pack-relative-relocs: bits [63:32] are at offset +0 and bits [31:0] are
## at offset +4.
# RUN: llvm-mc -filetype=obj -triple=aarch64_be %p/Inputs/shared2.s -o shared-be.o
# RUN: ld.lld -shared shared-be.o -soname=so -o shared-be.so
# RUN: llvm-mc -filetype=obj -triple=aarch64_be -mattr=+pauth rel.s -o rel-be.o
# RUN: ld.lld -pie --apply-dynamic-relocs --check-dynamic-relocations rel-be.o shared-be.so -o rela-be
# RUN: llvm-readelf -x .got -x .test rela-be | FileCheck %s --check-prefix=RELA-BE
# RUN: ld.lld -pie -z rel --check-dynamic-relocations rel-be.o shared-be.so -o rel-be
# RUN: llvm-readelf -s -x .got -x .test rel-be | FileCheck %s --check-prefix=REL-BE
# RUN: ld.lld -pie -z rel -z pack-relative-relocs --check-dynamic-relocations rel-be.o shared-be.so -o rel-relr-be
# RUN: llvm-readelf -r -s -x .got -x .test rel-relr-be | FileCheck %s --check-prefix=REL-RELR-BE
# RUN: llvm-mc -filetype=obj -triple=aarch64_be -mattr=+pauth rela.s -o rela-be.o
# RUN: ld.lld -pie -z pack-relative-relocs rela-be.o shared-be.so -o rela-relr-be-default
# RUN: llvm-readelf -r -x .got -x .test rela-relr-be-default | FileCheck %s --check-prefix=RELA-RELR-BE
# RUN: ld.lld -pie --apply-dynamic-relocs --check-dynamic-relocations -z pack-relative-relocs rela-be.o shared-be.so -o rela-relr-be
# RUN: llvm-readelf -r -x .got -x .test rela-relr-be | FileCheck %s --check-prefix=RELA-RELR-BE

# RELA-BE:      Hex dump of section '.got':
# RELA-BE-NEXT: 0x{{[0-9a-f]+}} 80000000 00000000 80000000 00000000
# RELA-BE-NEXT: 0x{{[0-9a-f]+}} 80000000 00000000 a0000000 00000000
# RELA-BE-NEXT: 0x{{[0-9a-f]+}} 80000000 00000000 a0000000 00000000
# RELA-BE:      Hex dump of section '.test':
# RELA-BE-NEXT: 0x{{[0-9a-f]+}} 2000002a 00000000 8000002c 00000000
# RELA-BE-NEXT: 0x{{[0-9a-f]+}} 2000002d 00000000 2000002e 00000000
# RELA-BE-NEXT: 0x{{[0-9a-f]+}} 20000031 00000000 20000032 00000000
# RELA-BE-NEXT: 0x{{[0-9a-f]+}} 00000033 00000000 77200000 34000000
# RELA-BE-NEXT: 0x{{[0-9a-f]+}} 00

# REL-BE:      Symbol table '.symtab' contains {{.*}} entries:
# REL-BE:      {{0*}}[[#%x,LOCAL_FN_BE:]] {{.*}} FUNC LOCAL DEFAULT {{.*}} local_fn
# REL-BE:      Hex dump of section '.got':
# REL-BE-NEXT: 0x{{[0-9a-f]+}} 80000000 00000000 80000000 [[#%.8x,LOCAL_FN_BE]]
# REL-BE-NEXT: 0x{{[0-9a-f]+}} 80000000 00000000 a0000000 00000000
# REL-BE-NEXT: 0x{{[0-9a-f]+}} 80000000 00000000 a0000000 00000008
# REL-BE:      Hex dump of section '.test':
# REL-BE-NEXT: 0x{{[0-9a-f]+}} 2000002a 00000001 8000002c fffffffd
# REL-BE-NEXT: 0x{{[0-9a-f]+}} 2000002d 7fffffff 2000002e 80000000
# REL-BE-NEXT: 0x{{[0-9a-f]+}} 20000031 00001111 20000032 fffffffc
# REL-BE-NEXT: 0x{{[0-9a-f]+}} 00000033 00000000 77200000 34000000
# REL-BE-NEXT: 0x{{[0-9a-f]+}} 04

# REL-RELR-BE:      Relocation section '.rel.dyn' at offset {{.*}} contains 8 entries:
# REL-RELR-BE:      Relocation section '.relr.auth.dyn' at offset {{.*}} contains 4 entries:
# REL-RELR-BE:      Symbol table '.symtab' contains {{.*}} entries:
# REL-RELR-BE:      {{0*}}[[#%x,LOCAL_FN_BE:]] {{.*}} FUNC LOCAL DEFAULT {{.*}} local_fn
# REL-RELR-BE:      Hex dump of section '.got':
# REL-RELR-BE-NEXT: 0x{{[0-9a-f]+}} 80000000 00000000 80000000 [[#%.8x,LOCAL_FN_BE]]
# REL-RELR-BE-NEXT: 0x{{[0-9a-f]+}} 80000000 00000000 a0000000 00000000
# REL-RELR-BE-NEXT: 0x{{[0-9a-f]+}} 80000000 00000000 a0000000 00000008
# REL-RELR-BE:      Hex dump of section '.test':
# REL-RELR-BE-NEXT: 0x{{[0-9a-f]+}} 2000002a 00000001 8000002c fffffffd
# REL-RELR-BE-NEXT: 0x{{[0-9a-f]+}} 2000002d 7fffffff 2000002e 80000000
# REL-RELR-BE-NEXT: 0x{{[0-9a-f]+}} 20000031 00001111 20000032 fffffffc
# REL-RELR-BE-NEXT: 0x{{[0-9a-f]+}} 00000033 00000000 77200000 34000000
# REL-RELR-BE-NEXT: 0x{{[0-9a-f]+}} 04

# RELA-RELR-BE:      Relocation section '.rela.dyn' at offset {{.*}} contains 9 entries:
# RELA-RELR-BE:      Relocation section '.relr.auth.dyn' at offset {{.*}} contains 2 entries:
# RELA-RELR-BE:      Hex dump of section '.got':
# RELA-RELR-BE-NEXT: 0x{{[0-9a-f]+}} 80000000 00000000 80000000 00000000
# RELA-RELR-BE-NEXT: 0x{{[0-9a-f]+}} 80000000 00000000 a0000000 00000000
# RELA-RELR-BE-NEXT: 0x{{[0-9a-f]+}} 80000000 00000000 a0000000 00000000
# RELA-RELR-BE:      Hex dump of section '.test':
# RELA-RELR-BE-NEXT: 0x{{[0-9a-f]+}} 00000000 {{[0-9a-f]*[1-9a-f][0-9a-f]*}} 2000002a 00000001
# RELA-RELR-BE-NEXT: 0x{{[0-9a-f]+}} 8000002c fffffffd 2000002e 00000000
# RELA-RELR-BE-NEXT: 0x{{[0-9a-f]+}} 2000002f 00000000 20000031 00000000
# RELA-RELR-BE-NEXT: 0x{{[0-9a-f]+}} 20000032 00000000 77200000 33000000
# RELA-RELR-BE-NEXT: 0x{{[0-9a-f]+}} 00

## Verify preemptible R_AARCH64_AUTH_TLSDESC in a shared library under both
## --apply-dynamic-relocs (RELA) and -z rel (REL).
# RUN: llvm-mc -filetype=obj -triple=aarch64 -mattr=+pauth tls-preempt.s -o tls-preempt.o
# RUN: ld.lld -shared --apply-dynamic-relocs --check-dynamic-relocations tls-preempt.o -o tls-preempt-rela.so
# RUN: llvm-readelf -r -x .got tls-preempt-rela.so | FileCheck %s --check-prefix=TLS-PREEMPT-RELA
# RUN: ld.lld -shared -z rel --check-dynamic-relocations tls-preempt.o -o tls-preempt-rel.so
# RUN: llvm-readelf -r -x .got tls-preempt-rel.so | FileCheck %s --check-prefix=TLS-PREEMPT-REL

# TLS-PREEMPT-RELA:      Relocation section '.rela.dyn' at offset {{.*}} contains 1 entries:
# TLS-PREEMPT-RELA-NEXT:     Offset             Info             Type                   Symbol's Value  Symbol's Name + Addend
# TLS-PREEMPT-RELA-NEXT: {{0*}}[[#%x,GOT:]] {{.*}} R_AARCH64_AUTH_TLSDESC 0000000000000000 ext_tls + 0
# TLS-PREEMPT-RELA:      Hex dump of section '.got':
# TLS-PREEMPT-RELA-NEXT: 0x{{0*}}[[#GOT]] 00000000 00000080 00000000 000000a0

# TLS-PREEMPT-REL:      Relocation section '.rel.dyn' at offset {{.*}} contains 1 entries:
# TLS-PREEMPT-REL-NEXT:     Offset             Info             Type                   Symbol's Value  Symbol's Name
# TLS-PREEMPT-REL-NEXT: {{0*}}[[#%x,GOT:]] {{.*}} R_AARCH64_AUTH_TLSDESC 0000000000000000 ext_tls
# TLS-PREEMPT-REL:      Hex dump of section '.got':
# TLS-PREEMPT-REL-NEXT: 0x{{0*}}[[#GOT]] 00000000 00000080 00000000 000000a0

## Verify -z rel reports clean out-of-range errors (and no cascading internal
## linker errors) when implicit addends exceed signed 32-bit range.
# RUN: not ld.lld -pie -z rel --check-dynamic-relocations rela.o shared.so -o /dev/null 2>&1 | \
# RUN:   FileCheck %s --check-prefix=ERR-REL --implicit-check-not=error:
# RUN: not ld.lld -pie -z rel -z pack-relative-relocs --check-dynamic-relocations rela.o shared.so -o /dev/null 2>&1 | \
# RUN:   FileCheck %s --check-prefix=ERR-REL --implicit-check-not=error:
# RUN: ld.lld -pie -z rel --noinhibit-exec --check-dynamic-relocations rela.o shared.so -o /dev/null 2>&1 | \
# RUN:   FileCheck %s --check-prefix=WARN-REL --implicit-check-not=error:

# ERR-REL: error: rela.o:(.test+0x18): relocation R_AARCH64_AUTH_ABS64 out of range: 78187493530 is not in [-2147483648, 2147483647]; references '__ehdr_start'
# ERR-REL: error: rela.o:(.test+0x20): relocation R_AARCH64_AUTH_ABS64 out of range: -78187493530 is not in [-2147483648, 2147483647]; references '__ehdr_start'
# ERR-REL: error: rela.o:(.test+0x30): relocation R_AARCH64_AUTH_ABS64 out of range: 78187493530 is not in [-2147483648, 2147483647]; references 'zed2'

# WARN-REL: warning: rela.o:(.test+0x18): relocation R_AARCH64_AUTH_ABS64 out of range: 78187493530 is not in [-2147483648, 2147483647]; references '__ehdr_start'
# WARN-REL: warning: rela.o:(.test+0x20): relocation R_AARCH64_AUTH_ABS64 out of range: -78187493530 is not in [-2147483648, 2147483647]; references '__ehdr_start'
# WARN-REL: warning: rela.o:(.test+0x30): relocation R_AARCH64_AUTH_ABS64 out of range: 78187493530 is not in [-2147483648, 2147483647]; references 'zed2'

## Verify >32-bit signed GOT and signed TLSDESC targets succeed with
## --apply-dynamic-relocs (RELA) and report clean out-of-range errors with -z rel.
# RUN: llvm-mc -filetype=obj -triple=aarch64 -mattr=+pauth high.s -o high.o
# RUN: ld.lld -pie --image-base=0x100000000 --apply-dynamic-relocs --check-dynamic-relocations high.o -o high-rela
# RUN: not ld.lld -pie --image-base=0x100000000 -z rel --check-dynamic-relocations high.o -o /dev/null 2>&1 | \
# RUN:   FileCheck %s --check-prefix=ERR-HIGH --implicit-check-not=error:

# ERR-HIGH: error: <internal>:(.got+0x0): relocation R_AARCH64_AUTH_ABS64 out of range: {{.*}} is not in [-2147483648, 2147483647]; references 'local_fn'
# ERR-HIGH: error: <internal>:(.got+0x8): relocation R_AARCH64_AUTH_TLSDESC out of range: 2147483648 is not in [-2147483648, 2147483647]; references 'far_tls'

## Verify SHT_REL inputs with implicit addends in bits [31:0] clear bits [31:0]
## in RELA output (default, --apply-dynamic-relocs, and .relr.auth.dyn overflow
## to .rela.dyn) and preserve them in -z rel output.
# RUN: yaml2obj rel-input.yaml -o rel-input.o
# RUN: ld.lld -pie rel-input.o shared.so -o rel-in-rela
# RUN: llvm-readelf -r -x .test rel-in-rela | FileCheck %s --check-prefix=REL-IN-RELA
# RUN: ld.lld -pie --apply-dynamic-relocs --check-dynamic-relocations rel-input.o shared.so -o rel-in-rela-apply
# RUN: llvm-readelf -r -x .test rel-in-rela-apply | FileCheck %s --check-prefix=REL-IN-RELA
# RUN: ld.lld -pie --image-base=0x100000000 -z pack-relative-relocs --apply-dynamic-relocs --check-dynamic-relocations rel-input.o shared.so -o rel-in-overflow
# RUN: llvm-readelf -r -x .test rel-in-overflow | FileCheck %s --check-prefix=REL-IN-OVERFLOW
# RUN: ld.lld -pie -z rel --check-dynamic-relocations rel-input.o shared.so -o rel-in-rel
# RUN: llvm-readelf -r -x .test rel-in-rel | FileCheck %s --check-prefix=REL-IN-REL

# REL-IN-RELA:      Relocation section '.rela.dyn' at offset {{.*}} contains 3 entries:
# REL-IN-RELA-NEXT:     Offset             Info             Type                    Symbol's Value  Symbol's Name + Addend
# REL-IN-RELA-NEXT: {{0*}}[[#%x,TEST:]]  {{.*}} R_AARCH64_AUTH_RELATIVE           5
# REL-IN-RELA-NEXT: {{0*}}[[#TEST + 8]]  {{.*}} R_AARCH64_AUTH_RELATIVE           fffffffffffffffd
# REL-IN-RELA-NEXT: {{0*}}[[#TEST + 16]] {{.*}} R_AARCH64_AUTH_ABS64   0000000000000000 zed2 + 1111
# REL-IN-RELA:      Hex dump of section '.test':
# REL-IN-RELA-NEXT: 0x{{0*}}[[#TEST]]      00000000 2a000020 00000000 2c000080
# REL-IN-RELA-NEXT: 0x{{0*}}[[#TEST + 16]] 00000000 31000020

# REL-IN-OVERFLOW:      Relocation section '.rela.dyn' at offset {{.*}} contains 3 entries:
# REL-IN-OVERFLOW-NEXT:     Offset             Info             Type                    Symbol's Value  Symbol's Name + Addend
# REL-IN-OVERFLOW-NEXT: {{0*}}[[#%x,TEST:]]  {{.*}} R_AARCH64_AUTH_RELATIVE           100000005
# REL-IN-OVERFLOW-NEXT: {{0*}}[[#TEST + 8]]  {{.*}} R_AARCH64_AUTH_RELATIVE           fffffffd
# REL-IN-OVERFLOW-NEXT: {{0*}}[[#TEST + 16]] {{.*}} R_AARCH64_AUTH_ABS64   0000000000000000 zed2 + 1111
# REL-IN-OVERFLOW:      Hex dump of section '.test':
# REL-IN-OVERFLOW-NEXT: 0x{{0*}}[[#TEST]]      00000000 2a000020 00000000 2c000080
# REL-IN-OVERFLOW-NEXT: 0x{{0*}}[[#TEST + 16]] 00000000 31000020

# REL-IN-REL:      Relocation section '.rel.dyn' at offset {{.*}} contains 3 entries:
# REL-IN-REL-NEXT:     Offset             Info             Type                    Symbol's Value  Symbol's Name
# REL-IN-REL-NEXT: {{0*}}[[#%x,TEST:]]  {{.*}} R_AARCH64_AUTH_RELATIVE
# REL-IN-REL-NEXT: {{0*}}[[#TEST + 8]]  {{.*}} R_AARCH64_AUTH_RELATIVE
# REL-IN-REL-NEXT: {{0*}}[[#TEST + 16]] {{.*}} R_AARCH64_AUTH_ABS64   0000000000000000 zed2
# REL-IN-REL:      Hex dump of section '.test':
# REL-IN-REL-NEXT: 0x{{0*}}[[#TEST]]      05000000 2a000020 fdffffff 2c000080
# REL-IN-REL-NEXT: 0x{{0*}}[[#TEST + 16]] 11110000 31000020

## Verify non-zero low 32 bits in SHT_RELA inputs are cleared in RELA output
## (including .relr.auth.dyn overflow) and overwritten in -z rel output even
## when the relocation addend is 0.
# RUN: yaml2obj dirty-rela-input.yaml -o dirty-rela-input.o
# RUN: ld.lld -pie dirty-rela-input.o shared.so -o dirty-rela
# RUN: llvm-readelf -r -x .test dirty-rela | FileCheck %s --check-prefix=DIRTY-RELA
# RUN: ld.lld -pie --apply-dynamic-relocs --check-dynamic-relocations dirty-rela-input.o shared.so -o dirty-rela-apply
# RUN: llvm-readelf -r -x .test dirty-rela-apply | FileCheck %s --check-prefix=DIRTY-RELA
# RUN: ld.lld -pie --image-base=0x100000000 -z pack-relative-relocs --apply-dynamic-relocs --check-dynamic-relocations dirty-rela-input.o shared.so -o dirty-rela-overflow
# RUN: llvm-readelf -r -x .test dirty-rela-overflow | FileCheck %s --check-prefix=DIRTY-RELA-OVERFLOW
# RUN: ld.lld -pie -z rel --check-dynamic-relocations dirty-rela-input.o shared.so -o dirty-rel
# RUN: llvm-readelf -x .test dirty-rel | FileCheck %s --check-prefix=DIRTY-REL

# DIRTY-RELA:      Relocation section '.rela.dyn' at offset {{.*}} contains 3 entries:
# DIRTY-RELA-NEXT:     Offset             Info             Type                    Symbol's Value  Symbol's Name + Addend
# DIRTY-RELA-NEXT: {{0*}}[[#%x,TEST:]]  {{.*}} R_AARCH64_AUTH_RELATIVE           1
# DIRTY-RELA-NEXT: {{0*}}[[#TEST + 8]]  {{.*}} R_AARCH64_AUTH_ABS64   0000000000000000 zed2 + 0
# DIRTY-RELA-NEXT: {{0*}}[[#TEST + 16]] {{.*}} R_AARCH64_AUTH_ABS64   0000000000000000 zed2 + 22
# DIRTY-RELA:      Hex dump of section '.test':
# DIRTY-RELA-NEXT: 0x{{0*}}[[#TEST]]      00000000 2a000020 00000000 31000020
# DIRTY-RELA-NEXT: 0x{{0*}}[[#TEST + 16]] 00000000 32000020

# DIRTY-RELA-OVERFLOW:      Relocation section '.rela.dyn' at offset {{.*}} contains 3 entries:
# DIRTY-RELA-OVERFLOW-NEXT:     Offset             Info             Type                    Symbol's Value  Symbol's Name + Addend
# DIRTY-RELA-OVERFLOW-NEXT: {{0*}}[[#%x,TEST:]]  {{.*}} R_AARCH64_AUTH_RELATIVE           100000001
# DIRTY-RELA-OVERFLOW-NEXT: {{0*}}[[#TEST + 8]]  {{.*}} R_AARCH64_AUTH_ABS64   0000000000000000 zed2 + 0
# DIRTY-RELA-OVERFLOW-NEXT: {{0*}}[[#TEST + 16]] {{.*}} R_AARCH64_AUTH_ABS64   0000000000000000 zed2 + 22
# DIRTY-RELA-OVERFLOW:      Hex dump of section '.test':
# DIRTY-RELA-OVERFLOW-NEXT: 0x{{0*}}[[#TEST]]      00000000 2a000020 00000000 31000020
# DIRTY-RELA-OVERFLOW-NEXT: 0x{{0*}}[[#TEST + 16]] 00000000 32000020

# DIRTY-REL:      Hex dump of section '.test':
# DIRTY-REL-NEXT: 0x{{[0-9a-f]+}} 01000000 2a000020 00000000 31000020
# DIRTY-REL-NEXT: 0x{{[0-9a-f]+}} 22000000 32000020

#--- rela.s
.text
.globl _start
.type _start, @function
_start:
  adrp x0, :got_auth:local_fn
  ldr  x0, [x0, :got_auth_lo12:local_fn]
  adrp x1, :got_auth:bar2
  ldr  x1, [x1, :got_auth_lo12:bar2]

  adrp x0, :tlsdesc_auth:tls0
  ldr  x16, [x0, :tlsdesc_auth_lo12:tls0]
  add  x0, x0, :tlsdesc_auth_lo12:tls0
  .tlsauthdesccall tls0
  blraa x16, x0

  adrp x0, :tlsdesc_auth:tls8
  ldr  x16, [x0, :tlsdesc_auth_lo12:tls8]
  add  x0, x0, :tlsdesc_auth_lo12:tls8
  .tlsauthdesccall tls8
  blraa x16, x0
  ret

.type local_fn, @function
local_fn:
  ret

.section .test, "aw"
.p2align 3
.quad .test + 4
.quad (__ehdr_start + 1)@AUTH(da,42)
.quad (__ehdr_start - 3)@AUTH(ia,44,addr)
.quad (__ehdr_start + 0x123456789A)@AUTH(da,46)
.quad (__ehdr_start - 0x123456789A)@AUTH(da,47)
.quad (zed2 + 0x1111)@AUTH(da,49)
.quad (zed2 + 0x123456789A)@AUTH(da,50)
.byte 0x77
.quad (__ehdr_start + 4)@AUTH(da,51)

.section .tbss, "awT", @nobits
.p2align 3
tls0:
  .quad 0
tls8:
  .quad 0

#--- rel.s
.text
.globl _start
.type _start, @function
_start:
  adrp x0, :got_auth:local_fn
  ldr  x0, [x0, :got_auth_lo12:local_fn]
  adrp x1, :got_auth:bar2
  ldr  x1, [x1, :got_auth_lo12:bar2]

  adrp x0, :tlsdesc_auth:tls0
  ldr  x16, [x0, :tlsdesc_auth_lo12:tls0]
  add  x0, x0, :tlsdesc_auth_lo12:tls0
  .tlsauthdesccall tls0
  blraa x16, x0

  adrp x0, :tlsdesc_auth:tls8
  ldr  x16, [x0, :tlsdesc_auth_lo12:tls8]
  add  x0, x0, :tlsdesc_auth_lo12:tls8
  .tlsauthdesccall tls8
  blraa x16, x0
  ret

.type local_fn, @function
local_fn:
  ret

.section .test, "aw"
.p2align 3
.quad (__ehdr_start + 1)@AUTH(da,42)
.quad (__ehdr_start - 3)@AUTH(ia,44,addr)
.quad (__ehdr_start + 0x7fffffff)@AUTH(da,45)
.quad (__ehdr_start - 0x80000000)@AUTH(da,46)
.quad (zed2 + 0x1111)@AUTH(da,49)
.quad (zed2 - 4)@AUTH(da,50)
.quad bar2@AUTH(ia,51)
.byte 0x77
.quad (__ehdr_start + 4)@AUTH(da,52)

.section .tbss, "awT", @nobits
.p2align 3
tls0:
  .quad 0
tls8:
  .quad 0

#--- high.s
.text
.globl _start
.type _start, @function
_start:
  adrp x0, :got_auth:local_fn
  ldr  x0, [x0, :got_auth_lo12:local_fn]
  adrp x0, :tlsdesc_auth:far_tls
  ldr  x16, [x0, :tlsdesc_auth_lo12:far_tls]
  add  x0, x0, :tlsdesc_auth_lo12:far_tls
  .tlsauthdesccall far_tls
  blraa x16, x0
  ret

.type local_fn, @function
local_fn:
  ret

.section .tbss, "awT", @nobits
.p2align 3
  .space 0x80000000
far_tls:
  .quad 0

#--- tls-preempt.s
.text
  adrp x0, :tlsdesc_auth:ext_tls
  ldr  x16, [x0, :tlsdesc_auth_lo12:ext_tls]
  add  x0, x0, :tlsdesc_auth_lo12:ext_tls
  .tlsauthdesccall ext_tls
  blraa x16, x0
  ret

#--- rel-input.yaml
--- !ELF
FileHeader:
  Class:   ELFCLASS64
  Data:    ELFDATA2LSB
  Type:    ET_REL
  Machine: EM_AARCH64
Sections:
  - Name:         .text
    Type:         SHT_PROGBITS
    Flags:        [ SHF_ALLOC, SHF_EXECINSTR ]
    AddressAlign: 4
    Content:      c0035fd6
  - Name:         .test
    Type:         SHT_PROGBITS
    Flags:        [ SHF_WRITE, SHF_ALLOC ]
    AddressAlign: 8
    Content:      050000002a000020fdffffff2c0000801111000031000020
  - Name:         .rel.test
    Type:         SHT_REL
    Flags:        [ SHF_INFO_LINK ]
    Info:         .test
    Relocations:
      - Offset: 0x0
        Symbol: __ehdr_start
        Type:   R_AARCH64_AUTH_ABS64
      - Offset: 0x8
        Symbol: __ehdr_start
        Type:   R_AARCH64_AUTH_ABS64
      - Offset: 0x10
        Symbol: zed2
        Type:   R_AARCH64_AUTH_ABS64
Symbols:
  - Name:    _start
    Type:    STT_FUNC
    Section: .text
    Binding: STB_GLOBAL
  - Name:    __ehdr_start
    Binding: STB_GLOBAL
  - Name:    zed2
    Binding: STB_GLOBAL

#--- dirty-rela-input.yaml
--- !ELF
FileHeader:
  Class:   ELFCLASS64
  Data:    ELFDATA2LSB
  Type:    ET_REL
  Machine: EM_AARCH64
Sections:
  - Name:         .text
    Type:         SHT_PROGBITS
    Flags:        [ SHF_ALLOC, SHF_EXECINSTR ]
    AddressAlign: 4
    Content:      c0035fd6
  - Name:         .test
    Type:         SHT_PROGBITS
    Flags:        [ SHF_WRITE, SHF_ALLOC ]
    AddressAlign: 8
    Content:      efbeadde2a000020efbeadde31000020efbeadde32000020
  - Name:         .rela.test
    Type:         SHT_RELA
    Flags:        [ SHF_INFO_LINK ]
    Info:         .test
    Relocations:
      - Offset: 0x0
        Symbol: __ehdr_start
        Type:   R_AARCH64_AUTH_ABS64
        Addend: 1
      - Offset: 0x8
        Symbol: zed2
        Type:   R_AARCH64_AUTH_ABS64
        Addend: 0
      - Offset: 0x10
        Symbol: zed2
        Type:   R_AARCH64_AUTH_ABS64
        Addend: 0x22
Symbols:
  - Name:    _start
    Type:    STT_FUNC
    Section: .text
    Binding: STB_GLOBAL
  - Name:    __ehdr_start
    Binding: STB_GLOBAL
  - Name:    zed2
    Binding: STB_GLOBAL
