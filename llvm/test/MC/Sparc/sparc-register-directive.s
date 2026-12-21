## Like GNU as, .register declares how an application global register is used.
## In 64-bit objects a register declared #scratch or with a name gets an
## undefined STT_SPARC_REGISTER symbol whose value is the register number, so
## that the linker can check uses across objects. A #scratch register's symbol
## has an empty name. A register declared #ignore gets no symbol, and neither
## does any register in a 32-bit object.

# RUN: llvm-mc -triple=sparc %s | FileCheck %s --check-prefix=ASM
# RUN: llvm-mc -triple=sparcv9 %s | FileCheck %s --check-prefix=ASM
# RUN: llvm-mc -triple=sparcv9 -filetype=obj %s -o %t.64
# RUN: llvm-readelf -s %t.64 | FileCheck %s --check-prefix=SYM64
# RUN: llvm-readobj -s %t.64 | FileCheck %s --check-prefix=LLVM
# RUN: llvm-mc -triple=sparc -filetype=obj %s -o %t.32
# RUN: llvm-readelf -s %t.32 | FileCheck %s --check-prefix=SYM32

# RUN: not llvm-mc -triple=sparcv9 %s --defsym ERR=1 -o /dev/null 2>&1 | FileCheck %s --check-prefixes=ERR,ERR64 --implicit-check-not=error:
# RUN: not llvm-mc -triple=sparc %s --defsym ERR=1 -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR --implicit-check-not=error:
# RUN: not llvm-mc -triple=sparcv9 %s --defsym ERR2=1 -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR2 --implicit-check-not=error:

# ASM:      .register %g2, #scratch
# ASM-NEXT: .register %g3, #scratch
# ASM-NEXT: .register %g6, #ignore
# ASM-NEXT: .register %g7, myreg
# ASM-NEXT: .register %g2, #scratch

# SYM64:      Symbol table '.symtab' contains 4 entries:
# SYM64:      1: 0000000000000002 0 REGISTER GLOBAL DEFAULT UND {{$}}
# SYM64-NEXT: 2: 0000000000000003 0 REGISTER GLOBAL DEFAULT UND {{$}}
# SYM64-NEXT: 3: 0000000000000007 0 REGISTER GLOBAL DEFAULT UND myreg

# LLVM:      Name: myreg
# LLVM-NEXT: Value: 0x7
# LLVM-NEXT: Size: 0
# LLVM-NEXT: Binding: Global
# LLVM-NEXT: Type: Register (0xD)
# LLVM-NEXT: Other: 0
# LLVM-NEXT: Section: Undefined (0x0)

# SYM32: Symbol table '.symtab' contains 1 entries:

.ifndef ERR2
.register %g2, #scratch
.register %g3, #scratch
.register %g6, #ignore
.register %g7, myreg
## Declaring a register again the same way is fine.
.register %g2, #scratch
.endif

.ifdef ERR
# ERR: [[#@LINE+1]]:11: error: register syntax is .register %g[2367],{#scratch|symbolname|#ignore}
.register %g4, #scratch
# ERR: [[#@LINE+1]]:14: error: register syntax is .register %g[2367],{#scratch|symbolname|#ignore}
.register %g2
# ERR: [[#@LINE+1]]:16: error: register syntax is .register %g[2367],{#scratch|symbolname|#ignore}
.register %g2, #bogus
# ERR: [[#@LINE+1]]:16: error: register syntax is .register %g[2367],{#scratch|symbolname|#ignore}
.register %g7, %g1

## A 64-bit register may only be declared again the same way, and its symbol
## may not exist already.
# ERR64: [[#@LINE+1]]:11: error: redefinition of global register
.register %g2, #ignore
# ERR64: [[#@LINE+1]]:11: error: redefinition of global register
.register %g3, foo
# ERR64: [[#@LINE+1]]:11: error: redefinition of global register
.register %g7, other
.endif

.ifdef ERR2
call used
# ERR2: [[#@LINE+1]]:16: error: register symbol 'used' already defined
.register %g6, used
.endif
