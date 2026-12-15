# REQUIRES: aarch64
## Check that when inputs have a PAuthABI profile signing-schema that uses
## the B key for the global code and data keys then the GOT is signed using
## that key.
# RUN: rm -rf %t && split-file %s %t && cd %t

# RUN: llvm-mc -triple=aarch64-linux-gnu -filetype=obj signgot.s -o signgot.o

# RUN: llvm-mc -triple=aarch64-linux-gnu -filetype=obj shared.s -o shared.o
# RUN: ld.lld --shared shared.o -o shared.so

# RUN: llvm-mc -triple=aarch64-linux-gnu -filetype=obj iada-key-schema.s -o iada-key-schema.o
# RUN: ld.lld --pie -z pac-plt iada-key-schema.o signgot.o shared.so -o iada-signgot
# RUN: llvm-readelf --relocs -x .got iada-signgot | FileCheck --check-prefixes=IADA-GOT,RELOCS %s
# RUN: llvm-objdump --no-show-raw-insn -d iada-signgot | FileCheck --check-prefix=IADA-PLT %s

# RUN: llvm-mc -triple=aarch64-linux-gnu -filetype=obj iada-key-schema-private.s -o iada-key-schema-private.o
# RUN: ld.lld --pie -z pac-plt iada-key-schema-private.o signgot.o shared.so -o iada-private-signgot
# RUN: llvm-readelf --relocs -x .got iada-private-signgot | FileCheck --check-prefixes=IADA-GOT,RELOCS %s
# RUN: llvm-objdump --no-show-raw-insn -d iada-private-signgot | FileCheck --check-prefix=IADA-PLT %s

# RUN: llvm-mc -triple=aarch64-linux-gnu -filetype=obj ibdb-key-schema.s -o ibdb-key-schema.o
# RUN: ld.lld --pie -z pac-plt ibdb-key-schema.o signgot.o shared.so -o ibdb-signgot
# RUN: llvm-readelf --relocs -x .got ibdb-signgot | FileCheck --check-prefixes=IBDB-GOT,RELOCS %s
# RUN: llvm-objdump --no-show-raw-insn -d ibdb-signgot | FileCheck --check-prefix=IBDB-PLT %s

# RUN: llvm-mc -triple=aarch64-linux-gnu -filetype=obj ibdb-key-schema-private.s -o ibdb-key-schema-private.o
# RUN: ld.lld --pie -z pac-plt ibdb-key-schema-private.o signgot.o shared.so -o ibdb-private-signgot
# RUN: llvm-readelf --relocs -x .got ibdb-private-signgot | FileCheck --check-prefixes=IBDB-GOT,RELOCS %s
# RUN: llvm-objdump --no-show-raw-insn -d ibdb-private-signgot | FileCheck --check-prefix=IBDB-PLT %s

# RUN: llvm-mc -triple=aarch64-linux-gnu -filetype=obj private-no-keys.s -o private-no-keys.o
# RUN: ld.lld --pie -z pac-plt private-no-keys.o signgot.o shared.so -o private-signgot
# RUN: llvm-readelf --relocs -x .got private-signgot | FileCheck --check-prefixes=IADA-GOT,RELOCS %s
# RUN: llvm-objdump --no-show-raw-insn -d private-signgot | FileCheck --check-prefix=IADA-PLT %s

# RUN: llvm-mc -triple=aarch64-linux-gnu -filetype=obj schema-erra.s -o schema-erra.o
# RUN: not ld.lld schema-erra.o 2>&1 | FileCheck --check-prefixes=ERRI,ERRD %s
# RUN: llvm-mc -triple=aarch64-linux-gnu -filetype=obj schema-errb.s -o schema-errb.o
# RUN: not ld.lld schema-errb.o 2>&1 | FileCheck --check-prefixes=ERRI,ERRD %s
# RUN: llvm-mc -triple=aarch64-linux-gnu -filetype=obj schema-erri.s -o schema-erri.o
# RUN: not ld.lld schema-erri.o 2>&1 | FileCheck --check-prefixes=ERRI %s
# RUN: llvm-mc -triple=aarch64-linux-gnu -filetype=obj schema-errd.s -o schema-errd.o
# RUN: not ld.lld schema-errd.o 2>&1 | FileCheck --check-prefixes=ERRD %s

#--- iada-key-schema.s
 .aeabi_subsection aeabi_pauthabi, required, uleb128
 .aeabi_attribute Tag_PAuth_Platform, 0x1
 .aeabi_attribute Tag_PAuth_Schema, 0x100000000000027

#--- iada-key-schema-private.s
 .aeabi_subsection aeabi_pauthabi, required, uleb128
 .aeabi_attribute Tag_PAuth_Platform, 0x8000000000000000
 .aeabi_attribute Tag_PAuth_Schema, 0x10000000000027

## GOT Relocs showing AUTH relocations.
# RELOCS:      00000000000204c8  0000000000000411 R_AARCH64_AUTH_RELATIVE           10358
# RELOCS-NEXT: 00000000000204d0  0000000000000411 R_AARCH64_AUTH_RELATIVE           304d8

## Code pointers signed with IA key, data pointers with DA
# IADA-GOT: Hex dump of section '.got':
# IADA-GOT-NEXT: 0x000204c8 00000000 00000080 00000000 000000a0

# IADA-PLT: 0000000000010390 <fn@plt>:
# IADA-PLT-NEXT: 10390: adrp    x16, 0x30000
# IADA-PLT-NEXT:        ldr     x17, [x16, #0x4f8]
# IADA-PLT-NEXT:        add     x16, x16, #0x4f8
# IADA-PLT-NEXT:        braa    x17, x16
# IADA-PLT-NEXT:        nop
# IADA-PLT-NEXT:        nop

#--- ibdb-key-schema.s
 .aeabi_subsection aeabi_pauthabi, required, uleb128
 .aeabi_attribute Tag_PAuth_Platform, 0x1
 .aeabi_attribute Tag_PAuth_Schema, 0x100000000000077

#--- ibdb-key-schema-private.s
 .aeabi_subsection aeabi_pauthabi, required, uleb128
 .aeabi_attribute Tag_PAuth_Platform, 0x8000000000000000
 .aeabi_attribute Tag_PAuth_Schema, 0x100000000000077

## Code pointers signed with IB key, data pointers with DB
# IBDB-GOT: Hex dump of section '.got':
# IBDB-GOT-NEXT: 0x000204c8 00000000 00000090 00000000 000000b0

# IBDB-PLT: 0000000000010390 <fn@plt>:
# IBDB-PLT-NEXT: 10390: adrp    x16, 0x30000
# IBDB-PLT-NEXT:        ldr     x17, [x16, #0x4f8]
# IBDB-PLT-NEXT:        add     x16, x16, #0x4f8
# IBDB-PLT-NEXT:        brab    x17, x16
# IBDB-PLT-NEXT:        nop
# IBDB-PLT-NEXT:        nop

#--- private-no-keys.s
## Top-bit not set, do not opt-in to encoding keys in version. Expect IA, DA keys.
 .aeabi_subsection aeabi_pauthabi, required, uleb128
 .aeabi_attribute Tag_PAuth_Platform, 0x7000000000000000
 .aeabi_attribute Tag_PAuth_Schema, 0x0100000000000077

#--- schema-erra.s
## Illegal Code = DA, Data = IA
 .aeabi_subsection aeabi_pauthabi, required, uleb128
 .aeabi_attribute Tag_PAuth_Platform, 0x1
 .aeabi_attribute Tag_PAuth_Schema, 0x100000000000087

#--- schema-errb.s
## Illegal Code = DB, Data = IB
 .aeabi_subsection aeabi_pauthabi, required, uleb128
 .aeabi_attribute Tag_PAuth_Platform, 0x8000000000000000
 .aeabi_attribute Tag_PAuth_Schema, 0x1000000000000d7

#--- schema-erri.s
## Illegal Code = DA, Data = DA
 .aeabi_subsection aeabi_pauthabi, required, uleb128
 .aeabi_attribute Tag_PAuth_Platform, 0x8000000000000000
 .aeabi_attribute Tag_PAuth_Schema, 0x1000000000000a7

#--- schema-errd.s
## Illegal Code = IA, Data = IA
 .aeabi_subsection aeabi_pauthabi, required, uleb128
 .aeabi_attribute Tag_PAuth_Platform, 0x8000000000000000
 .aeabi_attribute Tag_PAuth_Schema, 0x100000000000007

# ERRI:      ld.lld: error: global code key must be IA or IB
# ERRD: ld.lld: error: global data key must be DA or DB

#--- shared.s
 .global fn
 .type fn, %function
fn:
 nop

#--- signgot.s
 .text
 .global _start
 .type _start, %function
_start:
 adrp x0, :got_auth: data_pointer
 ldr x0, :got_auth_lo12: data_pointer

 adrp x1, :got_auth: _start
 ldr x1, :got_auth_lo12: _start

 bl fn

 .data
 .global data_pointer
 .type data_pointer, %object
data_pointer:
 .xword 0
