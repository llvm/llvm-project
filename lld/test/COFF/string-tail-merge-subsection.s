# REQUIRES: x86

## The linker tail merges only sections with the name ".rdata". The linker
## also puts a grouped section (for example, .rdata$asan) in the .rdata output
## section. But the linker does not tail merge a grouped section. The name of
## the leader symbol has no effect on this rule.
##
## This rule is necessary for AddressSanitizer. An instrumented string literal
## keeps its ??_C@ name and its COMDAT, but it has a redzone. A different
## global variable must not use the storage of this redzone. This input has
## such literals: each .rdata$asan section contains a literal and then zero
## bytes.
##
## The object file has no address-significance table. Thus, only the section
## name prevents string tail merging for these sections. ICF also does not fold
## these sections. ICF makes all symbols of an object file without a table
## address-significant.

# RUN: llvm-mc -triple=x86_64-windows-msvc -filetype=obj -o %t.obj %s
# RUN: lld-link %t.obj /out:%t.exe /entry:main /subsystem:console /map:%t.map
# RUN: FileCheck %s < %t.map
# RUN: llvm-objdump -s -j .rdata %t.exe | FileCheck %s --check-prefix=DATA
# RUN: llvm-readobj --sections %t.exe | FileCheck %s --check-prefix=SECTIONS
# RUN: lld-link %t.obj /out:%t.exe /entry:main /subsystem:console /map:%t.map /opt:noicf /opt:lldtailmerge
# RUN: FileCheck %s < %t.map
# RUN: llvm-objdump -s -j .rdata %t.exe | FileCheck %s --check-prefix=DATA
# RUN: lld-link %t.obj /out:%t.exe /entry:main /subsystem:console /map:%t.map /opt:icf
# RUN: FileCheck %s < %t.map
# RUN: llvm-objdump -s -j .rdata %t.exe | FileCheck %s --check-prefix=DATA

## .rdata$asan contains "foo bar", "bar", "" and a second "". The linker does
## not fold the last three literals, and it does not put them in the tail of
## the "foo bar" padding. The linker continues to tail merge the literals in
## .rdata: "world" is in the tail of "hello world".
# CHECK:      0002:00000000 ??_C@asan_foo_bar
# CHECK-NEXT: 0002:00000010 ??_C@asan_bar
# CHECK-NEXT: 0002:00000018 ??_C@asan_empty
# CHECK-NEXT: 0002:00000020 ??_C@asan_empty2
# CHECK-NEXT: 0002:00000028 ??_C@hello_world
# CHECK-NEXT: 0002:0000002e ??_C@world

# DATA:      140002000 666f6f20 62617200 00000000 00000000  foo bar.........
# DATA-NEXT: 140002010 62617200 00000000 00000000 00000000  bar.............
# DATA-NEXT: 140002020 00000000 00000000 68656c6c 6f20776f  ........hello wo
# DATA-NEXT: 140002030 726c6400                             rld.

## The linker does not make a second output section for the grouped section.
# SECTIONS:     Name: .text
# SECTIONS:     Name: .rdata
# SECTIONS-NOT: Name: .rdata

.globl main
main:
.8byte "??_C@hello_world"
.8byte "??_C@world"
.8byte "??_C@asan_foo_bar"
.8byte "??_C@asan_bar"
.8byte "??_C@asan_empty"
.8byte "??_C@asan_empty2"

.section .rdata,"dr",discard,"??_C@hello_world"
.globl "??_C@hello_world"
"??_C@hello_world":
.asciz "hello world"

.section .rdata,"dr",discard,"??_C@world"
.globl "??_C@world"
"??_C@world":
.asciz "world"

.section .rdata$asan,"dr",discard,"??_C@asan_foo_bar"
.globl "??_C@asan_foo_bar"
.p2align 3
"??_C@asan_foo_bar":
.asciz "foo bar"
.zero 8

.section .rdata$asan,"dr",discard,"??_C@asan_bar"
.globl "??_C@asan_bar"
.p2align 3
"??_C@asan_bar":
.asciz "bar"
.zero 4

.section .rdata$asan,"dr",discard,"??_C@asan_empty"
.globl "??_C@asan_empty"
.p2align 3
"??_C@asan_empty":
.zero 8

.section .rdata$asan,"dr",discard,"??_C@asan_empty2"
.globl "??_C@asan_empty2"
.p2align 3
"??_C@asan_empty2":
.zero 8
