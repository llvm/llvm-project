# REQUIRES: x86

## Resolving an undefined symbol that a lazy object (/start-lib) defines parses
## that object on the spot, in the middle of reading the symbol table of the
## object that refers to it. The object being read must keep the section
## definitions it has put aside until the end of its own symbol table: the
## section symbols of its COMDAT sections and its associative sections.
## Here the function foo has unwind data (.xdata/.pdata, associative to foo)
## and an associative data section that nothing refers to.

# RUN: rm -rf %t && split-file %s %t
# RUN: llvm-mc -triple=x86_64-windows-msvc -filetype=obj %t/main.s -o %t/main.obj
# RUN: llvm-mc -triple=x86_64-windows-msvc -filetype=obj %t/lazy.s -o %t/lazy.obj

## The test only means something if the undefined symbol comes after the
## section symbols in main.obj.
# RUN: llvm-readobj --symbols %t/main.obj | FileCheck %s --check-prefix=SYMS
# SYMS: Name: .text$foo
# SYMS: Name: .xdata
# SYMS: Name: .rdata$foo
# SYMS: Name: .pdata
# SYMS: Name: bar

# RUN: lld-link /entry:foo /subsystem:console /out:%t/lazy.exe \
# RUN:   /start-lib %t/lazy.obj /end-lib %t/main.obj
# RUN: llvm-readobj --unwind %t/lazy.exe | FileCheck %s --check-prefix=UNWIND
# RUN: llvm-strings %t/lazy.exe | FileCheck %s --check-prefix=DATA

## The same link without /start-lib, for comparison.
# RUN: lld-link /entry:foo /subsystem:console /out:%t/eager.exe \
# RUN:   %t/lazy.obj %t/main.obj
# RUN: llvm-readobj --unwind %t/eager.exe | FileCheck %s --check-prefix=UNWIND
# RUN: llvm-strings %t/eager.exe | FileCheck %s --check-prefix=DATA

# UNWIND:      RuntimeFunction {
# UNWIND-NEXT:   StartAddress:
# DATA: associative data of foo

#--- main.s
        .section        .text$foo,"xr",discard,foo
        .globl  foo
        .seh_proc foo
foo:
        subq    $40, %rsp
        .seh_stackalloc 40
        .seh_endprologue
        callq   bar
        addq    $40, %rsp
        retq
        .seh_endproc

        .section        .rdata$foo,"dr",associative,foo
        .asciz  "associative data of foo"

#--- lazy.s
        .text
        .globl  bar
bar:
        retq
