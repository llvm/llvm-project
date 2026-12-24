## This reproduces a bug where perf data collected without brstack data and
## converted to basic-sample fdata is reported to contain no function profiles.

# REQUIRES: system-linux

# RUN: llvm-mc -filetype=obj -triple x86_64-unknown-unknown \
# RUN:   %s -o %t.o
# RUN: link_fdata --no-brstack %s %t.o %t.fdata
# RUN: link_fdata --no-lbr %s %t.o %t.legacy.fdata
# RUN: diff %t.fdata %t.legacy.fdata
# RUN: FileCheck %s --input-file %t.fdata --check-prefix=CHECK-FDATA

## LEGACY-HEADER-TO-REMOVE
## The compatibility option changes only the header, not the sample records.
# RUN: link_fdata --no-lbr --legacy-profile-headers %s %t.o %t.legacy.fdata
# RUN: sed '1s/^no_brstack/no_lbr/' %t.fdata > %t.expected-legacy.fdata
# RUN: diff %t.expected-legacy.fdata %t.legacy.fdata

# RUN: llvm-strip --strip-unneeded %t.o
# RUN: %clang %cflags %t.o -o %t.exe -Wl,-q -nostdlib
# RUN: llvm-bolt %t.exe -o %t.out --data %t.fdata --dyno-stats -ba \
# RUN:    --print-only=_start 2>&1 | FileCheck %s --check-prefix=CHECK-BOLT
# RUN: llvm-bolt %t.exe -o %t.lite.out --data %t.fdata --lite \
# RUN:    --lite-threshold-count=1 -v=1 2>&1 | FileCheck %s --check-prefix=CHECK-LITE
## Check that invalid fdata is detected.
# RUN: cp %t.fdata %t.invalid.fdata
# RUN: echo "invalid" >> %t.invalid.fdata
# RUN: llvm-bolt %t.exe -o %t.invalid.out --data %t.invalid.fdata \
# RUN:    2>&1 | FileCheck %s --check-prefix=CHECK-WARN

# CHECK-FDATA:      no_brstack
# CHECK-FDATA-NEXT: 1 _start [[#]] 1

# CHECK-BOLT: BOLT-INFO: pre-processing profile using branch profile reader
# CHECK-BOLT: BOLT-INFO: operating with basic samples profiling data (no brstack).
# CHECK-BOLT: BOLT-INFO: 1 out of 1 functions in the binary (100.0%) have non-empty execution profile
# CHECK-BOLT-NOT: WARNING: invalid profile data detected

# CHECK-LITE-NOT: BOLT-INFO: skipping processing _start per user request
# CHECK-LITE: BOLT-INFO: operating with basic samples profiling data (no brstack).

# CHECK-WARN: WARNING: invalid profile data detected at line {{[0-9]+}}. Possibly corrupted profile.

  .globl _start
  .type _start, %function
_start:
  pushq	%rbp
  movq	%rsp, %rbp
  cmpl  $0x0, %eax
a:
# FDATA: 1 _start #a# 1
  je b
  movl	$0x0, %eax
  jmp c
b:
  movl  $0x1, %eax
c:
  popq	%rbp
  retq
.size _start, .-_start
