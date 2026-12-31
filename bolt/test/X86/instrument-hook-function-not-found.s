## Test that BOLT reports an error, and does not crash, when it instruments a
## binary and finds no function at the address of a hook. BOLT hooks the start
## of the binary (the ELF entry point, DT_INIT or the first DT_INIT_ARRAY slot)
## and its end (DT_FINI or the first DT_FINI_ARRAY slot), and the runtime
## library continues with the function that was there.

# REQUIRES: system-linux,bolt-runtime,target=x86_64-{{.*}}

## Without DT_FINI, BOLT hooks the first DT_FINI_ARRAY slot. A function with
## default visibility in a shared object can be preempted: the relocation of
## the slot names the function and its addend is zero.
# RUN: llvm-mc -triple x86_64 -filetype=obj --defsym EXPORTED=1 %s -o %t.o
# RUN: %clang %cflags -shared %t.o -Wl,-q,-init=init_function -o %t.so
# RUN: llvm-readelf -dr %t.so | FileCheck --check-prefix=CHECK-EXPORTED %s \
# RUN:   --implicit-check-not="(FINI)"
# RUN: not llvm-bolt --instrument -o %t.out %t.so 2>&1 \
# RUN:   | FileCheck %s --check-prefix=CHECK-BOLT-FINI-ARRAY

## The same for a function that the shared object imports.
# RUN: llvm-mc -triple x86_64 -filetype=obj --defsym IMPORTED=1 %s \
# RUN:   -o %t.imported.o
# RUN: %clang %cflags -shared %t.imported.o -Wl,-q,-init=init_function \
# RUN:   -o %t.imported.so
# RUN: llvm-readelf -r %t.imported.so \
# RUN:   | FileCheck --check-prefix=CHECK-IMPORTED %s
# RUN: not llvm-bolt --instrument -o %t.imported.out %t.imported.so 2>&1 \
# RUN:   | FileCheck %s --check-prefix=CHECK-BOLT-FINI-ARRAY

## A function that has neither a symbol nor unwind information: the relocation
## of the slot is relative, and BOLT has no function at its addend.
# RUN: llvm-mc -triple x86_64 -filetype=obj --defsym NOSYMBOL=1 %s \
# RUN:   -o %t.nosymbol.o
# RUN: %clang %cflags -shared %t.nosymbol.o -Wl,-q,-init=init_function \
# RUN:   -o %t.nosymbol.so
# RUN: llvm-readelf -r %t.nosymbol.so \
# RUN:   | FileCheck --check-prefix=CHECK-NOSYMBOL %s
# RUN: not llvm-bolt --instrument -o %t.nosymbol.out %t.nosymbol.so 2>&1 \
# RUN:   | FileCheck %s --check-prefix=CHECK-BOLT-FINI-ARRAY

## With DT_FINI, BOLT hooks that entry. Here it is the address of a data
## object.
# RUN: %clang %cflags -shared %t.o -o %t.fini.so \
# RUN:   -Wl,-q,-init=init_function,-fini=not_a_function
# RUN: not llvm-bolt --instrument -o %t.fini.out %t.fini.so 2>&1 \
# RUN:   | FileCheck %s --check-prefix=CHECK-BOLT-FINI

## In a shared object BOLT hooks DT_INIT. Here it is the address of a data
## object.
# RUN: %clang %cflags -shared %t.o -o %t.init.so \
# RUN:   -Wl,-q,-init=not_a_function,-fini=fini_function
# RUN: not llvm-bolt --instrument -o %t.init.out %t.init.so 2>&1 \
# RUN:   | FileCheck %s --check-prefix=CHECK-BOLT-INIT

## Without DT_INIT, BOLT hooks the first DT_INIT_ARRAY slot of a shared
## object. Here the slot holds the function without a symbol.
# RUN: %clang %cflags -shared %t.nosymbol.o -Wl,-q,-fini=fini_function \
# RUN:   -o %t.init-array.so
# RUN: llvm-readelf -dr %t.init-array.so > %t.init-array.txt
# RUN: not llvm-bolt --instrument -o %t.init-array.out %t.init-array.so \
# RUN:   >> %t.init-array.txt 2>&1
# RUN: FileCheck %s --check-prefix=CHECK-INIT-ARRAY \
# RUN:   --input-file=%t.init-array.txt --implicit-check-not="(INIT)"

## In an executable BOLT hooks the ELF entry point. Here it is the address of
## a data object.
# RUN: %clang %cflags -pie %t.o -o %t.entry.exe \
# RUN:   -Wl,-q,-e,not_a_function,-fini=fini_function
# RUN: llvm-readelf -hl %t.entry.exe > %t.entry.txt
# RUN: not llvm-bolt --instrument -o %t.entry.out %t.entry.exe \
# RUN:   >> %t.entry.txt 2>&1
# RUN: FileCheck %s --check-prefix=CHECK-ENTRY --input-file=%t.entry.txt

## If BOLT finds the function, the hook is installed. In an executable with a
## fixed load address, the relocation of the first DT_FINI_ARRAY slot can name
## an absolute symbol of value zero that a shared library defines. Its addend
## is then the address of the function, as it is for a relative relocation.
# RUN: %clang %cflags -fPIC -shared %p/../Inputs/stub.c \
# RUN:   -Wl,--defsym=zero_base=0 -o %t.stub.so
# RUN: llvm-mc -triple x86_64 -filetype=obj --defsym OFFSET=0x600000 %s \
# RUN:   -o %t.offset.o
# RUN: %clang %cflags -no-pie %t.offset.o %t.stub.so \
# RUN:   -Wl,-q,-Ttext=0x600000 -o %t.exe
# RUN: llvm-readelf -drs %t.exe | FileCheck --check-prefix=CHECK-OFFSET %s \
# RUN:   --implicit-check-not="(FINI)"
# RUN: llvm-bolt --instrument -o %t.exe.out %t.exe \
# RUN:   | FileCheck %s --check-prefix=CHECK-BOLT-HOOKED
# RUN: llvm-readelf -drs %t.exe.out | FileCheck --check-prefix=CHECK-HOOKED %s

# CHECK-EXPORTED-DAG: (INIT)
# CHECK-EXPORTED-DAG: (FINI_ARRAY)
# CHECK-EXPORTED: R_X86_64_64 {{.*}} fini_function + 0
# CHECK-IMPORTED: R_X86_64_64 {{.*}} imported_function + 0
# CHECK-NOSYMBOL: R_X86_64_RELATIVE

# CHECK-BOLT-FINI-ARRAY: no function found for the first DT_FINI_ARRAY entry
# CHECK-BOLT-FINI: no function found for DT_FINI{{$}}
# CHECK-BOLT-INIT: no function found at start address 0x{{[0-9a-f]+}} (matches DT_INIT){{$}}

# CHECK-INIT-ARRAY: (INIT_ARRAY)
# CHECK-INIT-ARRAY: R_X86_64_RELATIVE [[#%x,ADDEND:]]
# CHECK-INIT-ARRAY: no function found at start address 0x[[#ADDEND]]

# CHECK-ENTRY: Entry point address: 0x[[#%x,ENTRY:]]
# CHECK-ENTRY: INTERP
# CHECK-ENTRY: no function found at start address 0x[[#ENTRY]]

# CHECK-OFFSET: (FINI_ARRAY)
# CHECK-OFFSET: R_X86_64_64 {{.*}} zero_base + 600000
# CHECK-OFFSET: {{0+}}600000 {{.*}} FUNC {{.*}} fini_function

# CHECK-BOLT-HOOKED: runtime library finalization was hooked via .fini_array

## The slot keeps its symbol, and its addend is __bolt_runtime_fini.
# CHECK-HOOKED: (FINI_ARRAY) 0x[[#%x,SLOT:]]
# CHECK-HOOKED: {{0+}}[[#%x,SLOT]] {{.*}} zero_base + [[#%x,FINI:]]
# CHECK-HOOKED: {{0+}}[[#%x,FINI]] {{.*}} __bolt_runtime_fini

    .text
    .globl fini_function
    .type fini_function, %function
fini_function:
    # BOLT errs when instrumenting without relocations; create a dummy one.
    .reloc 0, R_X86_64_NONE
    retq
    .size fini_function, .-fini_function

    .globl init_function
    .type init_function, %function
init_function:
    retq
    .size init_function, .-init_function

    .globl _start
    .type _start, %function
_start:
    retq
    .size _start, .-_start

.ifdef NOSYMBOL
## A function without a symbol. It is not at the start of its section, where
## the symbol of the section would make it a function for BOLT.
.Lno_symbol:
    retq
.endif

    .data
    .globl not_a_function
    .type not_a_function, %object
not_a_function:
    .quad 0
    .size not_a_function, .-not_a_function

.ifdef NOSYMBOL
    .section .init_array,"aw",@init_array
    .quad .Lno_symbol
.endif

    .section .fini_array,"aw",@fini_array
.ifdef EXPORTED
    .quad fini_function
.endif
.ifdef IMPORTED
    .quad imported_function
.endif
.ifdef NOSYMBOL
    .quad .Lno_symbol
.endif
.ifdef OFFSET
    .quad zero_base + OFFSET
.endif
