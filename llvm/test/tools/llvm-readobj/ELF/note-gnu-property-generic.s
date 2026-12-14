# REQUIRES: x86-registered-target
# RUN: rm -rf %t && split-file %s %t && cd %t

# RUN: llvm-mc -filetype=obj -triple x86_64-pc-linux-gnu 64.s -o 64.o
# RUN: llvm-readelf --notes 64.o | FileCheck %s --check-prefixes=GNU,GNU64
# RUN: llvm-readobj --elf-output-style LLVM --notes 64.o | FileCheck %s --check-prefixes=LLVM,LLVM64

# RUN: llvm-mc -filetype=obj -triple i386-pc-linux-gnu 32.s -o 32.o
# RUN: llvm-readelf --notes 32.o | FileCheck %s --check-prefixes=GNU,GNU32
# RUN: llvm-readobj --elf-output-style LLVM --notes 32.o | FileCheck %s --check-prefixes=LLVM,LLVM32

# GNU:          Displaying notes found in: .note.gnu.property
# GNU-NEXT:       Owner                 Data size       Description
# GNU64-NEXT:     GNU                   0x00000038      NT_GNU_PROPERTY_TYPE_0 (property note)
# GNU32-NEXT:     GNU                   0x0000002c      NT_GNU_PROPERTY_TYPE_0 (property note)
# GNU-NEXT:         Properties:  generic feature: frame-chain
# GNU-NEXT:         generic feature: <None>
# GNU-NEXT:         generic feature: frame-chain, <unknown flags: 0xf000f000>
# GNU-NEXT:         generic feature: <corrupt length: 0x0>

# LLVM:         NoteSections [
# LLVM-NEXT:      NoteSection {
# LLVM-NEXT:        Name: .note.gnu.property
# LLVM64-NEXT:      Offset: 0x40
# LLVM64-NEXT:      Size: 0x48
# LLVM32-NEXT:      Offset: 0x34
# LLVM32-NEXT:      Size: 0x3C
# LLVM-NEXT:        Notes [
# LLVM-NEXT:          {
# LLVM-NEXT:            Owner: GNU
# LLVM64-NEXT:          Data size: 0x38
# LLVM32-NEXT:          Data size: 0x2C
# LLVM-NEXT:            Type: NT_GNU_PROPERTY_TYPE_0 (property note)
# LLVM-NEXT:            Property [
# LLVM-NEXT:              generic feature: frame-chain
# LLVM-NEXT:              generic feature: <None>
# LLVM-NEXT:              generic feature: frame-chain, <unknown flags: 0xf000f000>
# LLVM-NEXT:              generic feature: <corrupt length: 0x0>
# LLVM-NEXT:            ]
# LLVM-NEXT:          }
# LLVM-NEXT:        ]
# LLVM-NEXT:      }
# LLVM-NEXT:    ]

#--- 64.s
.section ".note.gnu.property", "a"
.p2align 3
  .long 4           // Name length ("GNU\0")
  .long end - begin // Data length
  .long 5           // Type: NT_GNU_PROPERTY_TYPE_0
  .asciz "GNU"      // Name
  .p2align 3
begin:
  .long 0xb0000000  // Type: GNU_PROPERTY_1_AND
  .long 4           // Data size
  .long 1           // GNU_PROPERTY_1_FRAME_CHAIN
  .p2align 3        // Align to 8 bytes for ELF64

  .long 0xb0000000  // Type: GNU_PROPERTY_1_AND
  .long 4           // Data size
  .long 0           // Empty flags (<None>)
  .p2align 3

  .long 0xb0000000  // Type: GNU_PROPERTY_1_AND
  .long 4           // Data size
  .long 0xf000f001  // GNU_PROPERTY_1_FRAME_CHAIN + unknown bits
  .p2align 3

  .long 0xb0000000  // Type: GNU_PROPERTY_1_AND
  .long 0           // Corrupt data size (expected 4)
  .p2align 3
end:

#--- 32.s
.section ".note.gnu.property", "a"
.p2align 2
  .long 4           // Name length ("GNU\0")
  .long end - begin // Data length
  .long 5           // Type: NT_GNU_PROPERTY_TYPE_0
  .asciz "GNU"      // Name
  .p2align 2
begin:
  .long 0xb0000000  // Type: GNU_PROPERTY_1_AND
  .long 4           // Data size
  .long 1           // GNU_PROPERTY_1_FRAME_CHAIN
  .p2align 2        // Align to 4 bytes for ELF32

  .long 0xb0000000  // Type: GNU_PROPERTY_1_AND
  .long 4           // Data size
  .long 0           // Empty flags (<None>)
  .p2align 2

  .long 0xb0000000  // Type: GNU_PROPERTY_1_AND
  .long 4           // Data size
  .long 0xf000f001  // GNU_PROPERTY_1_FRAME_CHAIN + unknown bits
  .p2align 2

  .long 0xb0000000  // Type: GNU_PROPERTY_1_AND
  .long 0           // Corrupt data size (expected 4)
  .p2align 2
end:
