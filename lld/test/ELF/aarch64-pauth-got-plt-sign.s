# REQUIRES: aarch64
# RUN: rm -rf %t && split-file %s %t && cd %t

# RUN: cat iada-key-schema.s signgot.s > iada-signgot.s
# RUN: cat ibdb-key-schema.s signgot.s > ibdb-signgot.s
# RUN: cat iada-key-schema-private.s signgot.s > iada-private-signgot.s
# RUN: cat ibdb-key-schema-private.s signgot.s > ibdb-private-signgot.s

# RUN: llvm-mc -triple=aarch64-linux-gnu -filetype=obj shared.s -o shared.o
# RUN: ld.lld --shared shared.o -o shared.so

# RUN: llvm-mc -triple=aarch64-linux-gnu -mattr=+pauth iada-signgot.s -filetype=obj -o iada-signgot.o
# RUN: ld.lld --pie --no-relax -z pac-plt iada-signgot.o shared.so -o iada-signgot
# RUN: llvm-readelf --relocs -x .got iada-signgot | FileCheck --check-prefix=CHECK-IADA %s
# RUN: llvm-objdump --no-show-raw-insn -d iada-signgot | FileCheck --check-prefix=IADA-PLT %s

# RUN: llvm-mc -triple=aarch64-linux-gnu -mattr=+pauth iada-private-signgot.s -filetype=obj -o iada-private-signgot.o
# RUN: ld.lld --pie --no-relax -z pac-plt iada-private-signgot.o shared.so -o iada-private-signgot
# RUN: llvm-readelf --relocs -x .got iada-private-signgot | FileCheck --check-prefix=CHECK-IADA %s
# RUN: llvm-objdump --no-show-raw-insn -d iada-private-signgot | FileCheck --check-prefix=IADA-PLT %s

# RUN: llvm-mc -triple=aarch64-linux-gnu -mattr=+pauth ibdb-signgot.s -filetype=obj -o ibdb-signgot.o
# RUN: ld.lld --pie --no-relax -z pac-plt ibdb-signgot.o shared.so -o ibdb-signgot
# RUN: llvm-readelf --relocs -x .got ibdb-signgot | FileCheck --check-prefix=CHECK-IBDB %s
# RUN: llvm-objdump --no-show-raw-insn -d ibdb-signgot | FileCheck --check-prefix=IBDB-PLT %s

# RUN: llvm-mc -triple=aarch64-linux-gnu -mattr=+pauth ibdb-private-signgot.s -filetype=obj -o ibdb-private-signgot.o
# RUN: ld.lld --pie --no-relax -z pac-plt ibdb-private-signgot.o shared.so -o ibdb-private-signgot
# RUN: llvm-readelf --relocs -x .got ibdb-private-signgot | FileCheck --check-prefix=CHECK-IBDB %s
# RUN: llvm-objdump --no-show-raw-insn -d ibdb-private-signgot | FileCheck --check-prefix=IBDB-PLT %s

#--- iada-key-schema.s
 .aeabi_subsection aeabi_pauthabi, required, uleb128
 .aeabi_attribute Tag_PAuth_Platform, 0x1
 .aeabi_attribute Tag_PAuth_Schema, 0x100000000000227

#--- iada-key-schema-private.s
 .aeabi_subsection aeabi_pauthabi, required, uleb128
 .aeabi_attribute Tag_PAuth_Platform, 0x8000000000000000
 .aeabi_attribute Tag_PAuth_Schema, 0x100000000000227

## Code pointers signed with IA key, data pointers with DA
# CHECK-IADA:      00000000000204c8  0000000000000411 R_AARCH64_AUTH_RELATIVE           10358
# CHECK-IADA-NEXT: 00000000000204d0  0000000000000411 R_AARCH64_AUTH_RELATIVE           304d8

# CHECK-IADA: Hex dump of section '.got':
# CHECK-IADA-NEXT: 0x000204c8 00000000 00000080 00000000 000000a0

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
 .aeabi_attribute Tag_PAuth_Schema, 0x100000000000277

#--- ibdb-key-schema-private.s
 .aeabi_subsection aeabi_pauthabi, required, uleb128
 .aeabi_attribute Tag_PAuth_Platform, 0x1
 .aeabi_attribute Tag_PAuth_Schema, 0x100000000000277

## Code pointers signed with IB key, data pointers with DB
# CHECK-IBDB:      00000000000204c8  0000000000000411 R_AARCH64_AUTH_RELATIVE           10358
# CHECK-IBDB-NEXT: 00000000000204d0  0000000000000411 R_AARCH64_AUTH_RELATIVE           304d8

# CHECK-IBDB: Hex dump of section '.got':
# CHECK-IBDB-NEXT: 0x000204c8 00000000 00000090 00000000 000000b0

# IBDB-PLT: 0000000000010390 <fn@plt>:
# IBDB-PLT-NEXT: 10390: adrp    x16, 0x30000
# IBDB-PLT-NEXT:        ldr     x17, [x16, #0x4f8]
# IBDB-PLT-NEXT:        add     x16, x16, #0x4f8
# IBDB-PLT-NEXT:        brab    x17, x16
# IBDB-PLT-NEXT:        nop
# IBDB-PLT-NEXT:        nop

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
