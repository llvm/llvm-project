## Emit correct SPARC v9 ELF flags depending on feature options.
## - `-mattr=+vis` sets the EF_SPARC_SUN_US1 flag; and
## - `-mattr=+vis2` sets the EF_SPARC_SUN_US3 flag.

# RUN: llvm-mc -filetype=obj -triple sparcv9              %s -o - | llvm-readobj -h - | FileCheck %s --check-prefixes=ALL,EMPTY
# RUN: llvm-mc -filetype=obj -triple sparcv9 -mattr=+vis  %s -o - | llvm-readobj -h - | FileCheck %s --check-prefixes=ALL,VIS
# RUN: llvm-mc -filetype=obj -triple sparcv9 -mattr=+vis2 %s -o - | llvm-readobj -h - | FileCheck %s --check-prefixes=ALL,VIS2
# RUN: llvm-mc -filetype=obj -triple sparcv9 -mattr=+vis3 %s -o - | llvm-readobj -h - | FileCheck %s --check-prefixes=ALL,VIS3

# EMPTY:     Flags [ (0x0)
# VIS:       Flags [ (0x200)
# VIS-NEXT:      EF_SPARC_SUN_US1
# VIS2:      Flags [ (0xA00)
# VIS2-NEXT:     EF_SPARC_SUN_US1
# VIS2-NEXT:     EF_SPARC_SUN_US3
# VIS3:      Flags [ (0xA00)
# VIS3-NEXT:     EF_SPARC_SUN_US1
# VIS3-NEXT:     EF_SPARC_SUN_US3
# ALL-NEXT: ]
