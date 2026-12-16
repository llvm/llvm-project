# REQUIRES: x86
# RUN: split-file %s %t
# RUN: llvm-mc -filetype=obj -triple=x86_64 %t/unknown.s -o %t/unknown.o
# RUN: ld.lld --entry=0 --odr-report=%t/unknown.json %t/unknown.o -o %t/unknown 2>&1 | FileCheck %s --check-prefix=UNKNOWN --implicit-check-not="mixed ODR checker"
# RUN: FileCheck %s --check-prefix=EMPTY < %t/unknown.json
# RUN: llvm-mc -filetype=obj -triple=x86_64 %t/short.s -o %t/short.o
# RUN: ld.lld --entry=0 %t/short.o -o %t/short 2>&1 | FileCheck %s --check-prefix=SHORT
# RUN: yaml2obj %t/flags.yaml -o %t/flags.o
# RUN: llvm-readobj --sections %t/flags.o | FileCheck %s --check-prefix=FLAGS
# RUN: obj2yaml %t/flags.o | FileCheck %s --check-prefix=YAML
# RUN: not yaml2obj %t/bad-flags.yaml -o %t/bad-flags.o 2>&1 | FileCheck %s --check-prefix=BAD-FLAGS
# RUN: llvm-mc -filetype=obj -triple=x86_64 %t/empty.s -o %t/empty.o
# RUN: ld.lld --entry=0 %t/empty.o -o %t/empty
# RUN: llvm-readobj --sections %t/empty | FileCheck %s --check-prefix=EMPTY-OUTPUT

# UNKNOWN: warning: {{.*}}: invalid .llvm.odr section: invalid ODR role/mode flags; skipping
# EMPTY: "symbols_checked": 0
# EMPTY: "violations": []
# SHORT: warning: {{.*}}: invalid .llvm.odr section: truncated compression header; skipping
# FLAGS: Type: SHT_LLVM_ODRTAB
# FLAGS: SHF_LLVM_ODR_CHECK
# FLAGS: SHF_LLVM_ODR_MODE
# YAML: Type: SHT_LLVM_ODRTAB
# YAML: Flags: [ SHF_LLVM_ODR_CHECK, SHF_LLVM_ODR_MODE ]
# YAML: Type: SHT_PROGBITS
# YAML: Flags: [ SHF_WRITE, SHF_ALLOC ]
# BAD-FLAGS: error: unknown bit value
# EMPTY-OUTPUT-NOT: .llvm.odr

#--- empty.s
.section .llvm.odr,"0x2400000",@llvm_odrtab

#--- unknown.s
.section .llvm.odr,"0x2000000",@llvm_odrtab
.byte 255, 255, 255, 249
.byte 0, 0, 0, 0

#--- short.s
.section .llvm.odr,"0x2400800",@llvm_odrtab
.byte 255, 255, 255, 242

#--- flags.yaml
--- !ELF
FileHeader:
  Class: ELFCLASS64
  Data: ELFDATA2LSB
  Type: ET_REL
  Machine: EM_X86_64
Sections:
  - Name: renamed
    Type: SHT_LLVM_ODRTAB
    Flags: [ SHF_LLVM_ODR_CHECK, SHF_LLVM_ODR_MODE ]
    Content: "00000000"
  - Name: .data
    Type: SHT_PROGBITS
    Flags: [ SHF_WRITE, SHF_ALLOC ]

#--- bad-flags.yaml
--- !ELF
FileHeader:
  Class: ELFCLASS64
  Data: ELFDATA2LSB
  Type: ET_REL
  Machine: EM_X86_64
Sections:
  - Name: .data
    Type: SHT_PROGBITS
    Flags: [ SHF_LLVM_ODR_CHECK ]
