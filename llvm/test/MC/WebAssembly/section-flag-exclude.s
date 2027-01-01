# RUN: llvm-mc -triple=wasm32-unknown-unknown %s | FileCheck %s --check-prefix=ASM
# RUN: llvm-mc -triple=wasm32-unknown-unknown -filetype=obj %s -o %t.o
# RUN: obj2yaml %t.o | FileCheck %s
# RUN: llvm-readobj --sections %t.o | FileCheck %s --check-prefix=READOBJ

# Test the "e" section flag, which marks a custom section as excluded from
# linked modules (WASM_SECTION_FLAG_EXCLUDE).

# The flag makes the section a custom section regardless of its name.
  .section .excluded,"e",@
  .int8 1

  .section .custom_section.kept,"",@
  .int8 2

  .section .custom_section.also_excluded,"e",@
  .int8 3

# Excluded sections can be part of a COMDAT group.
  .section .grouped,"Ge",@,group,comdat
  .int8 4

# ASM:      .section .excluded,"e",@
# ASM:      .section .custom_section.kept,"",@
# ASM:      .section .custom_section.also_excluded,"e",@
# ASM:      .section .grouped,"Ge",@,group,comdat

# CHECK:      Sections:
# CHECK-NEXT:   - Type:            IMPORT
# CHECK:        - Type:            CUSTOM
# CHECK-NEXT:     Name:            .excluded
# CHECK-NEXT:     Payload:         '01'
# CHECK-NEXT:   - Type:            CUSTOM
# CHECK-NEXT:     Name:            kept
# CHECK-NEXT:     Payload:         '02'
# CHECK-NEXT:   - Type:            CUSTOM
# CHECK-NEXT:     Name:            also_excluded
# CHECK-NEXT:     Payload:         '03'
# CHECK-NEXT:   - Type:            CUSTOM
# CHECK-NEXT:     Name:            .grouped
# CHECK-NEXT:     Payload:         '04'
# CHECK-NEXT:   - Type:            CUSTOM
# CHECK-NEXT:     Name:            linking
# CHECK-NEXT:     Version:         2
# CHECK-NEXT:     TargetArch:      wasm32
# CHECK-NEXT:     Comdats:
# CHECK-NEXT:       - Name:            group
# CHECK-NEXT:         Entries:
# CHECK-NEXT:           - Kind:            SECTION
# CHECK-NEXT:             Index:           4
# CHECK-NEXT:     CustomSectionInfo:
# CHECK-NEXT:       - Index:           1
# CHECK-NEXT:         Flags:           [ EXCLUDE ]
# CHECK-NEXT:       - Index:           3
# CHECK-NEXT:         Flags:           [ EXCLUDE ]
# CHECK-NEXT:       - Index:           4
# CHECK-NEXT:         Flags:           [ EXCLUDE ]

# READOBJ:      Name: .excluded
# READOBJ-NEXT: Flags [ (0x1)
# READOBJ-NEXT:   EXCLUDE (0x1)
# READOBJ-NEXT: ]
# READOBJ:      Name: kept
# READOBJ-NOT:  Flags
# READOBJ:      Name: also_excluded
# READOBJ-NEXT: Flags [ (0x1)
