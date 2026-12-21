# REQUIRES: sparc
## A SPARC V9 STT_REGISTER symbol declares how an object uses an application
## register. GNU as emits one for each .register directive. lld ignores them.

# RUN: rm -rf %t && split-file %s %t && cd %t
# RUN: yaml2obj obj.yaml -o obj.o
# RUN: yaml2obj lib.yaml -o lib.so
# RUN: llvm-mc -filetype=obj -triple=sparcv9 main.s -o main.o
# RUN: llvm-mc -filetype=obj -triple=sparcv9 main2.s -o main2.o

## The register symbols of objects do not reach -shared, -pie or -r output.
# RUN: ld.lld -shared obj.o -o out.so
# RUN: llvm-readelf -s --dyn-syms out.so | FileCheck %s \
# RUN:   --implicit-check-not=REGISTER --implicit-check-not=myreg
# RUN: ld.lld -pie obj.o main.o lib.so -o out.pie
# RUN: llvm-readelf -s --dyn-syms out.pie | FileCheck %s \
# RUN:   --implicit-check-not=REGISTER --implicit-check-not=myreg
# RUN: ld.lld -r obj.o -o out.o
# RUN: llvm-readelf -s out.o | FileCheck %s \
# RUN:   --implicit-check-not=REGISTER --implicit-check-not=myreg
# CHECK: FUNC GLOBAL DEFAULT {{.*}} f

## The register symbols in the .dynsym of a shared object are ignored too, both
## from GNU ld (lib.so) and from lld (out.so).
# RUN: ld.lld main.o lib.so -o exe
# RUN: ld.lld main2.o out.so -o exe2

#--- obj.yaml
--- !ELF
FileHeader:
  Class:   ELFCLASS64
  Data:    ELFDATA2MSB
  Type:    ET_REL
  Machine: EM_SPARCV9
Sections:
  - Name:  .text
    Type:  SHT_PROGBITS
    Flags: [ SHF_ALLOC, SHF_EXECINSTR ]
    Size:  8
Symbols:
  - Name:    ''
    Type:    13
    Binding: STB_GLOBAL
    Value:   2
  - Name:    ''
    Type:    13
    Binding: STB_GLOBAL
    Value:   3
  - Name:    myreg
    Type:    13
    Binding: STB_GLOBAL
    Value:   7
  - Name:    f
    Type:    STT_FUNC
    Binding: STB_GLOBAL
    Section: .text

#--- lib.yaml
--- !ELF
FileHeader:
  Class:   ELFCLASS64
  Data:    ELFDATA2MSB
  Type:    ET_DYN
  Machine: EM_SPARCV9
Sections:
  - Name:  .text
    Type:  SHT_PROGBITS
    Flags: [ SHF_ALLOC, SHF_EXECINSTR ]
    Size:  8
DynamicSymbols:
  - Name:    ''
    Type:    13
    Binding: STB_GLOBAL
    Value:   2
  - Name:    foo
    Type:    STT_FUNC
    Binding: STB_GLOBAL
    Section: .text

#--- main.s
.globl _start
_start:
  call foo
  nop

#--- main2.s
.globl _start
_start:
  call f
  nop
