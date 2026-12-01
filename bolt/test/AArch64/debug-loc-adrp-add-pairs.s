## Check that BOLT preserves debug locations when rewriting ADR and literal LDR.

# RUN: llvm-mc -g -filetype=obj -triple=aarch64-unknown-unknown %s -o %t.o
# RUN: ld.lld --emit-relocs -e foo %t.o -o %t.exe
# RUN: llvm-objdump -d %t.exe > %t.dump
# RUN: llvm-bolt --update-debug-sections %t.exe -o %t.bolt

# RUN: llvm-objdump -d %t.bolt >> %t.dump
# RUN: llvm-dwarfdump --debug-line %t.bolt >> %t.dump
# RUN: FileCheck %s < %t.dump

# CHECK: <foo>:
# CHECK-NEXT: nop
# CHECK-NEXT: adr x0, {{.*}} <table>
# CHECK: <bar>:
# CHECK-NEXT: nop
# CHECK-NEXT: ldr x0, {{.*}} <table>

# CHECK: <foo>:
# CHECK-NEXT: [[#%x,FOO:]]: {{.*}} adrp x0,
# CHECK-NEXT: add x0, x0,
# CHECK: <bar>:
# CHECK-NEXT: [[#%x,BAR:]]: {{.*}} adrp x0,
# CHECK-NEXT: ldr x0, [x0,

# CHECK: 0x{{0*}}[[#FOO]] {{.*}} is_stmt{{$}}
# CHECK: 0x{{0*}}[[#BAR]] {{.*}} is_stmt{{$}}

        .data
        .p2align 3
table:
    .xword 2
    .size table,.-table


        .text
        .globl foo
        .type foo,@function
foo:
    adrp x0, table

    add x0, x0, :lo12:table
    ret
    .size foo,.-foo

        .text
        .type bar,@function
bar:
    nop

    ldr x0, table
    ret
    .size bar,.-bar
