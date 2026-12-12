# REQUIRES: x86

# RUN: llvm-mc -filetype=obj -triple=x86_64-windows %s -o %t.obj
# RUN: lld-link /dll /entry:main /nodefaultlib /threads:1 /debug /debugtype:cv /out:%t.plain.dll %t.obj
# RUN: lld-link /dll /entry:main /nodefaultlib /threads:1 /debug /debugtype:cv,fixup /out:%t.fixup.dll %t.obj
# RUN: llvm-objcopy --dump-section .pdata=%t.plain.pdata %t.plain.dll %t.plain-copy.dll
# RUN: llvm-objcopy --dump-section .pdata=%t.fixup.pdata %t.fixup.dll %t.fixup-copy.dll
# RUN: diff %t.plain.pdata %t.fixup.pdata
# RUN: llvm-readobj --file-headers --sections --unwind %t.fixup.dll > %t.txt
# RUN: llvm-pdbutil dump --fixups %t.fixup.pdb >> %t.txt
# RUN: FileCheck %s < %t.txt

# Order the entries by start, end, then unwind RVA. The unwind FIXUP for
# each entry must follow it to its final slot.
# CHECK:      ImageBase: 0x[[#%X,BASE:]]
# CHECK:      ExceptionTableRVA: 0x[[#%X,PDATA:]]
# CHECK-NEXT: ExceptionTableSize: 0x30
# CHECK:      Name: .text
# CHECK:      VirtualAddress: 0x[[#%X,TEXT:]]
# CHECK:      Name: .rdata
# CHECK:      VirtualAddress: 0x[[#%X,UNWIND:]]
# CHECK:      RuntimeFunction {
# CHECK-NEXT:   StartAddress: (0x[[#BASE + TEXT]])
# CHECK-NEXT:   EndAddress: (0x[[#BASE + TEXT + 1]])
# CHECK-NEXT:   UnwindInfoAddress: (0x[[#BASE + UNWIND + 8]])
# CHECK:      RuntimeFunction {
# CHECK-NEXT:   StartAddress: (0x[[#BASE + TEXT]])
# CHECK-NEXT:   EndAddress: (0x[[#BASE + TEXT + 1]])
# CHECK-NEXT:   UnwindInfoAddress: (0x[[#BASE + UNWIND + 12]])
# CHECK:      RuntimeFunction {
# CHECK-NEXT:   StartAddress: (0x[[#BASE + TEXT]])
# CHECK-NEXT:   EndAddress: (0x[[#BASE + TEXT + 2]])
# CHECK-NEXT:   UnwindInfoAddress: (0x[[#BASE + UNWIND]])
# CHECK:      RuntimeFunction {
# CHECK-NEXT:   StartAddress: (0x[[#BASE + TEXT + 4]])
# CHECK-NEXT:   EndAddress: (0x[[#BASE + TEXT + 5]])
# CHECK-NEXT:   UnwindInfoAddress: (0x[[#BASE + UNWIND + 4]])
# CHECK:      Fixup Data
# CHECK:      Records: 13
# CHECK:      [[#%.8X,PDATA + 8]]  | .pdata | [[#%.8X,UNWIND + 8]]  | .rdata | AMD64_ADDR32NB
# CHECK:      [[#%.8X,PDATA + 20]] | .pdata | [[#%.8X,UNWIND + 12]] | .rdata | AMD64_ADDR32NB
# CHECK:      [[#%.8X,PDATA + 32]] | .pdata | [[#%.8X,UNWIND]]      | .rdata | AMD64_ADDR32NB
# CHECK:      [[#%.8X,PDATA + 44]] | .pdata | [[#%.8X,UNWIND + 4]]  | .rdata | AMD64_ADDR32NB

        .text
        .globl main
main:
        retq
        .fill 4, 1, 0x90

        .section .rdata,"dr"
unwind0:
        .long 1
unwind1:
        .long 1
unwind2:
        .long 1
unwind3:
        .long 1

        .section .pdata,"dr"
        .rva main
        .rva main + 2
        .rva unwind0
        .rva main
        .rva main + 1
        .rva unwind3
        .rva main + 4
        .rva main + 5
        .rva unwind1
        .rva main
        .rva main + 1
        .rva unwind2
