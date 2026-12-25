# REQUIRES: x86
## ld64 only emits a version load command for static output when the user
## opts in via -version_load_command.

# RUN: llvm-mc -filetype=obj -triple=x86_64-apple-darwin %s -o %t.o

# RUN: %no-lsystem-lld -arch x86_64 -platform_version macos 13.0 13.0 \
# RUN:     -static -o %t/static %t.o
# RUN: llvm-objdump --macho --all-headers %t/static | FileCheck %s

# CHECK:      cmd LC_SEGMENT_64
# CHECK-NOT:  cmd LC_BUILD_VERSION
# CHECK-NOT:  cmd LC_VERSION_MIN
# CHECK:      cmd LC_MAIN

# RUN: %no-lsystem-lld -arch x86_64 -platform_version macos 13.0 13.0 \
# RUN:     -static -version_load_command -o %t/ver %t.o
# RUN: llvm-objdump --macho --all-headers %t/ver | FileCheck %s --check-prefix=VER
# VER: cmd LC_BUILD_VERSION

## Dynamic output keeps its version load command unconditionally.
# RUN: %no-lsystem-lld -arch x86_64 -platform_version macos 13.0 13.0 \
# RUN:     -o %t/dyn %t.o
# RUN: llvm-objdump --macho --all-headers %t/dyn | FileCheck %s --check-prefix=DYN
# DYN: cmd LC_BUILD_VERSION

## -add_split_seg_info is accepted without the undocumented-option warning.
# RUN: %no-lsystem-lld -arch x86_64 -platform_version macos 13.0 13.0 \
# RUN:     -add_split_seg_info -o %t/split %t.o 2>&1 | FileCheck %s --check-prefix=SPLIT
# SPLIT-NOT: is undocumented

.globl _main
_main:
  ret
