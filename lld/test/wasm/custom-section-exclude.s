## Custom sections flagged WASM_SECTION_FLAG_EXCLUDE are dropped from linked
## modules but kept, with their flag, in relocatable output.

# RUN: split-file %s %t
# RUN: llvm-mc -filetype=obj -triple=wasm32-unknown-unknown %t/main.s -o %t/main.o
# RUN: llvm-mc -filetype=obj -triple=wasm32-unknown-unknown %t/plain.s -o %t/plain.o
# RUN: llvm-mc -filetype=obj -triple=wasm32-unknown-unknown %t/ref.s -o %t/ref.o

## The excluded section is dropped from a final link, together with its
## relocations.
# RUN: wasm-ld --no-gc-sections %t/main.o -o %t/main.wasm
# RUN: obj2yaml %t/main.wasm | FileCheck %s --check-prefix=FINAL \
# RUN:   --implicit-check-not=.swift_modhash
# RUN: wasm-ld --emit-relocs %t/main.o -o %t/main-relocs.wasm
# RUN: obj2yaml %t/main-relocs.wasm | FileCheck %s --check-prefix=FINAL \
# RUN:   --implicit-check-not=.swift_modhash \
# RUN:   --implicit-check-not=CustomSectionInfo

# FINAL:        - Type:            CUSTOM
# FINAL-NEXT:     Name:            kept

## A relocatable link keeps the section, its relocations and its flag, so a
## later final link still drops it.
# RUN: wasm-ld -r %t/main.o -o %t/main.r.o
# RUN: obj2yaml %t/main.r.o | FileCheck %s --check-prefix=RELOC
# RUN: wasm-ld --no-gc-sections %t/main.r.o -o %t/main2.wasm
# RUN: obj2yaml %t/main2.wasm | FileCheck %s --check-prefix=FINAL \
# RUN:   --implicit-check-not=.swift_modhash

# RELOC:        - Type:            CUSTOM
# RELOC-NEXT:     Relocations:
# RELOC-NEXT:       - Type:            R_WASM_FUNCTION_OFFSET_I32
# RELOC:          Name:            .swift_modhash
# RELOC-NEXT:     Payload:         '{{[0-9A-F]+}}01020304'
# RELOC-NEXT:   - Type:            CUSTOM
# RELOC-NEXT:     Name:            kept
# RELOC-NEXT:     Payload:         6B657074
# RELOC-NEXT:   - Type:            CUSTOM
# RELOC-NEXT:     Name:            linking
# RELOC:              Kind:            SECTION
# RELOC-NEXT:         Flags:           [ BINDING_LOCAL ]
# RELOC-NEXT:         Section:         [[#EXCLUDED:]]
# RELOC:          CustomSectionInfo:
# RELOC-NEXT:       - Index:           [[#EXCLUDED]]
# RELOC-NEXT:         Flags:           [ EXCLUDE ]

## Merging an excluded section with a same-named section that does not have
## the flag produces a section without the flag.
# RUN: wasm-ld -r %t/main.o %t/plain.o -o %t/mixed.r.o
# RUN: obj2yaml %t/mixed.r.o | FileCheck %s --check-prefix=MIXED

# MIXED:          Name:            .swift_modhash
# MIXED-NEXT:     Payload:         {{[0-9A-F]+}}01020304AA
# MIXED-NOT:      CustomSectionInfo:

## A section that is part of the output must not refer to an excluded one,
## except for debug sections, where such references become tombstones.
# RUN: not wasm-ld %t/ref.o -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERR
# RUN: llvm-mc -filetype=obj -triple=wasm32-unknown-unknown %t/debug.s -o %t/debug.o
# RUN: wasm-ld %t/debug.o -o %t/debug.wasm
# RUN: obj2yaml %t/debug.wasm | FileCheck %s --check-prefix=DEBUG \
# RUN:   --implicit-check-not=.excluded

# ERR: error: {{.*}}ref.o:(user): relocation refers to excluded section .excluded

# DEBUG:          Name:            .debug_info
# DEBUG-NEXT:     Payload:         FFFFFFFF

## Relocations in excluded sections are ignored: in PIC links a data reference
## from an excluded section would otherwise need a GOT.mem import.
# RUN: llvm-mc -filetype=obj -triple=wasm32-unknown-unknown %t/got.s -o %t/got.o
# RUN: wasm-ld -pie --experimental-pic --no-gc-sections \
# RUN:   --unresolved-symbols=import-dynamic %t/got.o -o %t/got.wasm
# RUN: obj2yaml %t/got.wasm | FileCheck %s --check-prefix=PIC \
# RUN:   --implicit-check-not=GOT.mem --implicit-check-not=.excluded
# RUN: wasm-ld -shared --experimental-pic %t/got.o -o %t/got.so
# RUN: obj2yaml %t/got.so | FileCheck %s --check-prefix=PIC \
# RUN:   --implicit-check-not=GOT.mem --implicit-check-not=.excluded

# PIC: Type: CODE

## COMDAT selection applies to excluded sections as usual.
# RUN: llvm-mc -filetype=obj -triple=wasm32-unknown-unknown %t/comdat1.s -o %t/comdat1.o
# RUN: llvm-mc -filetype=obj -triple=wasm32-unknown-unknown %t/comdat2.s -o %t/comdat2.o
# RUN: wasm-ld -r %t/comdat1.o %t/comdat2.o -o %t/comdat.r.o
# RUN: obj2yaml %t/comdat.r.o | FileCheck %s --check-prefix=COMDAT
# RUN: wasm-ld %t/comdat1.o %t/comdat2.o -o %t/comdat.wasm
# RUN: obj2yaml %t/comdat.wasm | FileCheck %s --check-prefix=FINAL-COMDAT \
# RUN:   --implicit-check-not=.excluded

# COMDAT:          Name:            .excluded
# COMDAT-NEXT:     Payload:         '01'
# COMDAT:          CustomSectionInfo:
# COMDAT-NEXT:       - Index:
# COMDAT-NEXT:         Flags:           [ EXCLUDE ]

# FINAL-COMDAT: Type: CODE

#--- main.s
  .globl _start
_start:
  .functype _start () -> ()
  end_function

  .globl foo
foo:
  .functype foo () -> ()
  end_function

  .section .swift_modhash,"e",@
  .int32 foo
  .int8 1
  .int8 2
  .int8 3
  .int8 4

  .section .custom_section.kept,"",@
  .ascii "kept"

#--- plain.s
  .section .custom_section..swift_modhash,"",@
  .int8 0xaa

#--- ref.s
  .globl _start
_start:
  .functype _start () -> ()
  end_function

  .section .excluded,"e",@
.Lexcluded:
  .int8 1

  .section .custom_section.user,"",@
  .int32 .Lexcluded

#--- debug.s
  .globl _start
_start:
  .functype _start () -> ()
  end_function

  .section .excluded,"e",@
.Lexcluded:
  .int8 1

  .section .debug_info,"",@
  .int32 .Lexcluded

#--- got.s
  .globl _start
_start:
  .functype _start () -> ()
  end_function

  .section .excluded,"e",@
  .int32 undef_data

#--- comdat1.s
  .globl _start
_start:
  .functype _start () -> ()
  end_function

  .section .excluded,"eG",@,grp,comdat
  .int8 1

#--- comdat2.s
  .section .excluded,"eG",@,grp,comdat
  .int8 2
