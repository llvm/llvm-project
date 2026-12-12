# Test that BOLT instruments a statically linked PIE using entry point
# patching, and does not misclassify a dynamically linked PIE without a
# PT_INTERP header (e.g. linked with --no-dynamic-linker or using a relative
# interpreter stub) as a static PIE when DT_NEEDED entries are present.

# REQUIRES: system-linux,bolt-runtime,target=x86_64-{{.*}}

# RUN: rm -rf %t && split-file %s %t
# RUN: llvm-mc -triple x86_64 -filetype=obj %t/main-init.s -o %t/main-init.o

# Static PIE (DF_1_PIE, no PT_INTERP, no DT_NEEDED):
# Using lld directly without specifying an interpreter or shared libraries
# produces a static PIE.
# RUN: ld.lld -q -pie -o %t/static.exe %t/main-init.o
# RUN: llvm-bolt --instrument --instrumentation-sleep-time=1 \
# RUN:   -o %t/static.out %t/static.exe 2>&1 | FileCheck %s

# Dynamic PIE without PT_INTERP (DF_1_PIE, no PT_INTERP, DT_NEEDED present):
# RUN: llvm-mc -triple x86_64 -filetype=obj %t/lib.s -o %t/lib.o
# RUN: ld.lld -shared -soname=libfoo.so %t/lib.o -o %t/libfoo.so

# Case 1: DT_INIT / DT_FINI hooks.
# RUN: ld.lld -q -pie -o %t/dyn-init.exe %t/main-init.o %t/libfoo.so
# RUN: llvm-readelf -l -d %t/dyn-init.exe | FileCheck --check-prefix=CHECK-ELF %s
# RUN: llvm-bolt --instrument -o %t/dyn-init.bolt %t/dyn-init.exe 2>&1 \
# RUN:   | FileCheck --check-prefix=CHECK-INIT \
# RUN:     --implicit-check-not="static pie executable detected" %s

# Case 2: .init_array / .fini_array hooks (no DT_INIT / DT_FINI).
# RUN: llvm-mc -triple x86_64 -filetype=obj %t/main-array.s -o %t/main-array.o
# RUN: ld.lld -q -pie -o %t/dyn-array.exe %t/main-array.o %t/libfoo.so
# RUN: llvm-readelf -l -d %t/dyn-array.exe | FileCheck --check-prefix=CHECK-ELF %s
# RUN: llvm-bolt --instrument -o %t/dyn-array.bolt %t/dyn-array.exe 2>&1 \
# RUN:   | FileCheck --check-prefix=CHECK-ARRAY \
# RUN:     --implicit-check-not="static pie executable detected" %s

# CHECK: static pie executable detected
# CHECK: runtime library initialization was hooked via ELF Header Entry Point

# CHECK-ELF-NOT: INTERP
# CHECK-ELF: (NEEDED) Shared library: [libfoo.so]
# CHECK-ELF: (FLAGS_1) PIE

# CHECK-INIT: BOLT-WARNING: adjusted runtime-lib-init-hook to 'init' due to absence of INTERP header
# CHECK-INIT: BOLT-INFO: runtime library initialization was hooked via DT_INIT
# CHECK-INIT: BOLT-INFO: runtime library finalization was hooked via DT_FINI

# CHECK-ARRAY: BOLT-WARNING: adjusted runtime-lib-init-hook to 'init' due to absence of INTERP header
# CHECK-ARRAY: BOLT-INFO: runtime library initialization was hooked via .init_array entry
# CHECK-ARRAY: BOLT-INFO: runtime library finalization was hooked via .fini_array entry

#--- lib.s
    .text
    .globl foo
    .type foo, %function
foo:
    retq
    .size foo, .-foo

#--- main-init.s
    .text
    .globl _start
    .type _start, %function
_start:
    # BOLT errs when instrumenting without relocations; create a dummy one.
    .reloc 0, R_X86_64_NONE
    retq
    .size _start, .-_start

    .globl _init
    .type _init, %function
_init:
    ret
    .size _init, .-_init

    .globl _fini
    .type _fini, %function
_fini:
    ret
    .size _fini, .-_fini

#--- main-array.s
    .text
    .globl _start
    .type _start, %function
_start:
    callq foo@PLT
    retq
    .size _start, .-_start

    .type my_init, %function
my_init:
    retq
    .size my_init, .-my_init

    .type my_fini, %function
my_fini:
    retq
    .size my_fini, .-my_fini

    .section .init_array,"aw",@init_array
    .p2align 3
    .quad my_init

    .section .fini_array,"aw",@fini_array
    .p2align 3
    .quad my_fini
