# REQUIRES: aarch64, x86
## Test generic GNU_PROPERTY_1_AND (GNU_PROPERTY_1_FRAME_CHAIN) merging,
## 64-bit/32-bit emission, coexistence with arch-specific properties, and
## -z frame-chain-report={none,warning,error}.

# RUN: rm -rf %t && split-file %s %t && cd %t
# RUN: llvm-mc -filetype=obj -triple=aarch64 fc1.s -o fc1.o
# RUN: llvm-mc -filetype=obj -triple=aarch64 fc2.s -o fc2.o
# RUN: llvm-mc -filetype=obj -triple=aarch64 no-fc.s -o no-fc.o
# RUN: llvm-mc -filetype=obj -triple=aarch64 fc-bti.s -o fc-bti.o
# RUN: llvm-mc -filetype=obj -triple=aarch64 bti-only.s -o bti-only.o
# RUN: llvm-mc -filetype=obj -triple=aarch64 short.s -o short.o
# RUN: llvm-mc -filetype=obj -triple=i686-linux-gnu i386-fc-ibt.s -o i386-fc-ibt.o

## Set when all inputs have GNU_PROPERTY_1_FRAME_CHAIN (also emits PT_GNU_PROPERTY).
# RUN: ld.lld fc1.o fc2.o -o out --fatal-warnings
# RUN: llvm-readelf -l -n out | FileCheck --check-prefix=FC %s

# FC:      GNU_PROPERTY
# FC:      Displaying notes found in: .note.gnu.property
# FC-NEXT:   Owner                 Data size       Description
# FC-NEXT:   GNU                   0x00000010      NT_GNU_PROPERTY_TYPE_0 (property note)
# FC-NEXT:     Properties:  generic feature: frame-chain

## Preserved through relocatable link (-r).
# RUN: ld.lld -r fc1.o fc2.o -o rel.o --fatal-warnings
# RUN: llvm-readelf -n rel.o | FileCheck --check-prefix=FC-NOTE %s

# FC-NOTE:      Displaying notes found in: .note.gnu.property
# FC-NOTE-NEXT:   Owner                 Data size       Description
# FC-NOTE-NEXT:   GNU                   0x00000010      NT_GNU_PROPERTY_TYPE_0 (property note)
# FC-NOTE-NEXT:     Properties:  generic feature: frame-chain

## Cleared if any input lacks GNU_PROPERTY_1_FRAME_CHAIN.
# RUN: ld.lld fc1.o no-fc.o -o out.no --fatal-warnings
# RUN: llvm-readelf -n out.no | count 0

## Coexistence with AArch64 FEATURE_1_AND (0xb0000000 emitted before 0xc0000000).
# RUN: ld.lld fc-bti.o -o out.both --fatal-warnings
# RUN: llvm-readelf -n out.both | FileCheck --check-prefix=FC-BTI %s

# FC-BTI:      Displaying notes found in: .note.gnu.property
# FC-BTI-NEXT:   Owner                 Data size       Description
# FC-BTI-NEXT:   GNU                   0x00000020      NT_GNU_PROPERTY_TYPE_0 (property note)
# FC-BTI-NEXT:     Properties:  generic feature: frame-chain
# FC-BTI-NEXT:     aarch64 feature: BTI

## Independent AND merging: BTI survives even when frame-chain is dropped.
# RUN: ld.lld fc-bti.o bti-only.o -o out.bti-only --fatal-warnings
# RUN: llvm-readelf -n out.bti-only | FileCheck --check-prefix=BTI-ONLY %s

# BTI-ONLY:      GNU                   0x00000010      NT_GNU_PROPERTY_TYPE_0 (property note)
# BTI-ONLY-NEXT:   Properties:  aarch64 feature: BTI
# BTI-ONLY-NOT:    frame-chain

## ELF32 with both GNU_PROPERTY_1_AND and GNU_PROPERTY_X86_FEATURE_1_AND
## (checks 12-byte entry stride: 0x0c + 0x0c = 0x18).
# RUN: ld.lld i386-fc-ibt.o -o out.i386 --fatal-warnings
# RUN: llvm-readelf -n out.i386 | FileCheck --check-prefix=I386-BOTH %s

# I386-BOTH:      Displaying notes found in: .note.gnu.property
# I386-BOTH-NEXT:   Owner                 Data size       Description
# I386-BOTH-NEXT:   GNU                   0x00000018      NT_GNU_PROPERTY_TYPE_0 (property note)
# I386-BOTH-NEXT:     Properties:  generic feature: frame-chain
# I386-BOTH-NEXT:     x86 feature: IBT

## -z frame-chain-report={none,warning,error}
# RUN: ld.lld fc1.o no-fc.o -z frame-chain-report=none -o /dev/null 2>&1 | count 0
# RUN: ld.lld fc1.o fc2.o -z frame-chain-report=error -o /dev/null 2>&1 | count 0
# RUN: ld.lld fc1.o no-fc.o -z frame-chain-report=warning -o /dev/null 2>&1 | FileCheck --check-prefix=WARN %s
# RUN: not ld.lld fc1.o no-fc.o -z frame-chain-report=error -o /dev/null 2>&1 | FileCheck --check-prefix=ERR %s
# RUN: not ld.lld fc1.o -z frame-chain-report=invalid -o /dev/null 2>&1 | FileCheck --check-prefix=INVALID %s

# WARN: warning: no-fc.o: -z frame-chain-report: file does not have GNU_PROPERTY_1_FRAME_CHAIN property
# WARN-NOT: {{.}}
# ERR: error: no-fc.o: -z frame-chain-report: file does not have GNU_PROPERTY_1_FRAME_CHAIN property
# ERR-NOT: {{.}}
# INVALID: error: unknown -z frame-chain-report= value 'invalid'

## Truncated GNU_PROPERTY_1_AND entry.
# RUN: not ld.lld short.o -o /dev/null 2>&1 | FileCheck --check-prefix=SHORT %s
# SHORT: error: short.o:(.note.gnu.property+0x10): GNU_PROPERTY_1_AND entry is too short

## Target without arch-specific FEATURE_1_AND (EM_ARM, ELF32).
## Covers default: break in readGnuProperty(), the hoisted generic loop in
## readSecurityNotes(), and GnuPropertySection::writeTo() with andFeatures == 0.
# RUN: yaml2obj arm-fc.yaml -o arm-fc.o
# RUN: yaml2obj arm-no-fc.yaml -o arm-no-fc.o
# RUN: ld.lld arm-fc.o -o out.arm --fatal-warnings
# RUN: llvm-readelf -l -n out.arm | FileCheck --check-prefix=ARM-FC %s
# RUN: ld.lld arm-fc.o arm-no-fc.o -o out.arm.no --fatal-warnings
# RUN: llvm-readelf -n out.arm.no | count 0
# RUN: not ld.lld arm-fc.o arm-no-fc.o -z frame-chain-report=error -o /dev/null 2>&1 \
# RUN:   | FileCheck --check-prefix=ARM-ERR %s

# ARM-FC:      GNU_PROPERTY
# ARM-FC:      Displaying notes found in: .note.gnu.property
# ARM-FC-NEXT:   Owner                 Data size       Description
# ARM-FC-NEXT:   GNU                   0x0000000c      NT_GNU_PROPERTY_TYPE_0 (property note)
# ARM-FC-NEXT:     Properties:  generic feature: frame-chain

# ARM-ERR: error: arm-no-fc.o: -z frame-chain-report: file does not have GNU_PROPERTY_1_FRAME_CHAIN property

## All 3 AArch64 properties together: GNU_PROPERTY_1_AND (0x10) +
## GNU_PROPERTY_AARCH64_FEATURE_1_AND (0x10) + GNU_PROPERTY_AARCH64_FEATURE_PAUTH (0x18) = 0x38.
# RUN: llvm-mc -filetype=obj -triple=aarch64 fc-bti-pauth.s -o fc-bti-pauth.o
# RUN: ld.lld fc-bti-pauth.o -o out.all3 --fatal-warnings
# RUN: llvm-readelf -n out.all3 | FileCheck --check-prefix=ALL3 %s

# ALL3:      Displaying notes found in: .note.gnu.property
# ALL3-NEXT:   Owner                 Data size       Description
# ALL3-NEXT:   GNU                   0x00000038      NT_GNU_PROPERTY_TYPE_0 (property note)
# ALL3-NEXT:     Properties:  generic feature: frame-chain
# ALL3-NEXT:     aarch64 feature: BTI
# ALL3-NEXT:     AArch64 PAuth ABI core info: platform 0x2a (unknown), version 0x1

## Static archive (.a): unreferenced member is ignored; extracted member is reported.
# RUN: llvm-mc -filetype=obj -triple=aarch64 arch-used-bad.s -o arch-used-bad.o
# RUN: llvm-mc -filetype=obj -triple=aarch64 arch-unused-bad.s -o arch-unused-bad.o
# RUN: llvm-ar rcs lib.a arch-used-bad.o arch-unused-bad.o
# RUN: ld.lld fc1.o lib.a -z frame-chain-report=error -o out.arch.ok --fatal-warnings
# RUN: llvm-readelf -n out.arch.ok | FileCheck --check-prefix=FC-NOTE %s
# RUN: not ld.lld fc1.o lib.a -u used_bad -z frame-chain-report=error -o /dev/null 2>&1 \
# RUN:   | FileCheck --check-prefix=ARCH-ERR %s

# ARCH-ERR:     error: lib.a(arch-used-bad.o): -z frame-chain-report: file does not have GNU_PROPERTY_1_FRAME_CHAIN property
# ARCH-ERR-NOT: arch-unused-bad.o

## Multiple GNU_PROPERTY_1_AND notes in one .o (per-object |=) + future unknown bits (0x3 & 0x3 == 0x3).
# RUN: llvm-mc -filetype=obj -triple=aarch64 multi-note-1.s -o multi-note-1.o
# RUN: llvm-mc -filetype=obj -triple=aarch64 multi-note-2.s -o multi-note-2.o
# RUN: ld.lld multi-note-1.o multi-note-2.o -o out.multi --fatal-warnings
# RUN: llvm-readelf -n out.multi | FileCheck --check-prefix=MULTI %s
# RUN: ld.lld multi-note-1.o fc2.o -o out.multi.and --fatal-warnings
# RUN: llvm-readelf -n out.multi.and | FileCheck --check-prefix=FC-NOTE %s

# MULTI:      Displaying notes found in: .note.gnu.property
# MULTI-NEXT:   Owner                 Data size       Description
# MULTI-NEXT:   GNU                   0x00000010      NT_GNU_PROPERTY_TYPE_0 (property note)
# MULTI-NEXT:     Properties:  generic feature: frame-chain, <unknown flags: 0x2>

#--- fc1.s
.section ".note.gnu.property", "a"
.p2align 3
  .long 4
  .long 0x10
  .long 5
  .asciz "GNU"
  .long 0xb0000000 // GNU_PROPERTY_1_AND
  .long 4
  .long 1          // GNU_PROPERTY_1_FRAME_CHAIN
  .long 0

.text
.globl _start
_start:
  ret

#--- fc2.s
.section ".note.gnu.property", "a"
.p2align 3
  .long 4
  .long 0x10
  .long 5
  .asciz "GNU"
  .long 0xb0000000 // GNU_PROPERTY_1_AND
  .long 4
  .long 1          // GNU_PROPERTY_1_FRAME_CHAIN
  .long 0

.text
.globl foo
foo:
  ret

#--- no-fc.s
.text
.globl bar
bar:
  ret

#--- fc-bti.s
.section ".note.gnu.property", "a"
.p2align 3
  .long 4
  .long 0x20
  .long 5
  .asciz "GNU"
  .long 0xb0000000 // GNU_PROPERTY_1_AND
  .long 4
  .long 1          // GNU_PROPERTY_1_FRAME_CHAIN
  .long 0
  .long 0xc0000000 // GNU_PROPERTY_AARCH64_FEATURE_1_AND
  .long 4
  .long 1          // GNU_PROPERTY_AARCH64_FEATURE_1_BTI
  .long 0

.text
.globl _start
_start:
  ret

#--- bti-only.s
.section ".note.gnu.property", "a"
.p2align 3
  .long 4
  .long 0x10
  .long 5
  .asciz "GNU"
  .long 0xc0000000 // GNU_PROPERTY_AARCH64_FEATURE_1_AND
  .long 4
  .long 1          // GNU_PROPERTY_AARCH64_FEATURE_1_BTI
  .long 0

.text
.globl baz
baz:
  ret

#--- short.s
.section ".note.gnu.property", "a"
.p2align 3
  .long 4
  .long 0x08
  .long 5
  .asciz "GNU"
  .long 0xb0000000 // GNU_PROPERTY_1_AND
  .long 0          // Corrupt size (< 4)

#--- i386-fc-ibt.s
.section ".note.gnu.property", "a"
.p2align 2
  .long 4
  .long 0x18
  .long 5
  .asciz "GNU"
  .long 0xb0000000 // GNU_PROPERTY_1_AND
  .long 4
  .long 1          // GNU_PROPERTY_1_FRAME_CHAIN
  .long 0xc0000002 // GNU_PROPERTY_X86_FEATURE_1_AND
  .long 4
  .long 1          // GNU_PROPERTY_X86_FEATURE_1_IBT

.text
.globl _start
_start:
  ret

#--- arm-fc.yaml
--- !ELF
FileHeader:
  Class:   ELFCLASS32
  Data:    ELFDATA2LSB
  Type:    ET_REL
  Machine: EM_ARM
  Flags:   [ EF_ARM_EABI_VER5 ]
Sections:
  - Name:         .text
    Type:         SHT_PROGBITS
    Flags:        [ SHF_ALLOC, SHF_EXECINSTR ]
    AddressAlign: 4
    Content:      '1eff2fe1'
  - Name:         .note.gnu.property
    Type:         SHT_NOTE
    Flags:        [ SHF_ALLOC ]
    AddressAlign: 4
    Notes:
      - Name: GNU
        Type: NT_GNU_PROPERTY_TYPE_0
        # LE uint32s: pr_type=0xb0000000, pr_datasz=4, pr_data=1
        Desc: '000000B00400000001000000'
Symbols:
  - Name:    _start
    Section: .text
    Binding: STB_GLOBAL

#--- arm-no-fc.yaml
--- !ELF
FileHeader:
  Class:   ELFCLASS32
  Data:    ELFDATA2LSB
  Type:    ET_REL
  Machine: EM_ARM
  Flags:   [ EF_ARM_EABI_VER5 ]
Sections:
  - Name:         .text
    Type:         SHT_PROGBITS
    Flags:        [ SHF_ALLOC, SHF_EXECINSTR ]
    AddressAlign: 4
    Content:      '1eff2fe1'
Symbols:
  - Name:    bar
    Section: .text
    Binding: STB_GLOBAL

#--- fc-bti-pauth.s
.section ".note.gnu.property", "a"
.p2align 3
  .long 4
  .long 0x38
  .long 5
  .asciz "GNU"
  .long 0xb0000000 // GNU_PROPERTY_1_AND
  .long 4
  .long 1          // GNU_PROPERTY_1_FRAME_CHAIN
  .long 0
  .long 0xc0000000 // GNU_PROPERTY_AARCH64_FEATURE_1_AND
  .long 4
  .long 1          // GNU_PROPERTY_AARCH64_FEATURE_1_BTI
  .long 0
  .long 0xc0000001 // GNU_PROPERTY_AARCH64_FEATURE_PAUTH
  .long 16
  .quad 42         // platform
  .quad 1          // version

.text
.globl _start
_start:
  ret

#--- arch-used-bad.s
.text
.globl used_bad
used_bad:
  ret

#--- arch-unused-bad.s
.text
.globl unused_bad
unused_bad:
  ret

#--- multi-note-1.s
.section ".note.gnu.property", "a"
.p2align 3
  // First NT_GNU_PROPERTY_TYPE_0 note: bit 0 (frame-chain)
  .long 4
  .long 0x10
  .long 5
  .asciz "GNU"
  .long 0xb0000000
  .long 4
  .long 1
  .long 0

  // Second NT_GNU_PROPERTY_TYPE_0 note: bit 1 (future unknown bit)
  .long 4
  .long 0x10
  .long 5
  .asciz "GNU"
  .long 0xb0000000
  .long 4
  .long 2
  .long 0

.text
.globl _start
_start:
  ret

#--- multi-note-2.s
.section ".note.gnu.property", "a"
.p2align 3
  .long 4
  .long 0x10
  .long 5
  .asciz "GNU"
  .long 0xb0000000
  .long 4
  .long 3          // bits 0 and 1
  .long 0

.text
.globl m2
m2:
  ret
