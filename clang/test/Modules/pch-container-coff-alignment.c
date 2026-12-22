// Check that the AST file is read correctly from an object file PCM, even when
// the clangast section contents aren't aligned within the file.

// REQUIRES: aarch64-registered-target
// RUN: rm -rf %t
// RUN: split-file %s %t

// RUN: %clang_cc1 -triple aarch64-unknown-windows-msvc \
// RUN:   -fmodules -fimplicit-module-maps -fmodules-cache-path=%t/cache \
// RUN:   -fmodule-format=obj -fno-modules-global-index -fsyntax-only \
// RUN:   %t/t.c -I %t

// Re-wrap the AST file in a COFF object we control, so that the alignment of
// the clangast section doesn't depend on what the COFF writer emits.
// llvm-objcopy lays out object file sections without any padding, so the
// clangast section starts right after the 1-byte .pad section at offset
// 20 (file header) + 2 * 40 (section headers) + 1 (.pad) = 0x65.
// RUN: yaml2obj %t/base.yaml -o %t/base.o
// RUN: llvm-objcopy --dump-section clangast=%t/M.ast %t/cache/*/M-*.pcm
// RUN: llvm-objcopy --add-section clangast=%t/M.ast %t/base.o %t/cache/*/M-*.pcm
// RUN: llvm-readobj --sections %t/cache/*/M-*.pcm | FileCheck %s
// CHECK:      Name: clangast
// CHECK-NEXT: VirtualSize:
// CHECK-NEXT: VirtualAddress:
// CHECK-NEXT: RawDataSize:
// CHECK-NEXT: PointerToRawData: 0x65{{$}}

// Read the PCM from disk.
// RUN: %clang_cc1 -triple aarch64-unknown-windows-msvc \
// RUN:   -fmodules -fimplicit-module-maps -fmodules-cache-path=%t/cache \
// RUN:   -fmodule-format=obj -fno-modules-global-index -fsyntax-only \
// RUN:   %t/t.c -I %t -Rmodule-import 2>&1 | FileCheck %s --check-prefix=IMPORT
// IMPORT: remark: importing module 'M' from '{{.*}}M-{{.*}}.pcm'
// IMPORT-NOT: remark: building module

// Build the global module index, which reads the PCM from disk too.
// RUN: %clang_cc1 -triple aarch64-unknown-windows-msvc \
// RUN:   -fmodules -fimplicit-module-maps -fmodules-cache-path=%t/cache \
// RUN:   -fmodule-format=obj -fsyntax-only %t/t.c -I %t

//--- base.yaml
--- !COFF
header:
  Machine:         IMAGE_FILE_MACHINE_ARM64
  Characteristics: [ ]
sections:
  - Name:            .pad
    Characteristics: [ IMAGE_SCN_CNT_INITIALIZED_DATA, IMAGE_SCN_MEM_READ ]
    SectionData:     '00'
symbols:
...
//--- module.modulemap
module M { header "m.h" }
//--- m.h
int m(void);
//--- t.c
#include "m.h"
