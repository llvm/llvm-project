## Check that -lite-threshold-pct limits processing to the hottest functions
## with profile, and that it is ignored when there is no profile data to rank.

# RUN: llvm-mc -filetype=obj -triple x86_64-unknown-unknown %s -o %t.o
# RUN: link_fdata %s %t.o %t.fdata --nmtool llvm-nm
# RUN: link_fdata %s %t.o %t.nomatch.fdata FDATA_NOMATCH --nmtool llvm-nm
# RUN: %clang %cflags %t.o -o %t.exe -Wl,-q

# RUN: llvm-bolt %t.exe -o %t.null --data %t.fdata --lite-threshold-pct=100 \
# RUN:   -v=1 2>&1 | FileCheck %s --check-prefix=CHECK-PROFILE

# CHECK-PROFILE: BOLT-INFO: limiting processing to functions with at least 1500 invocations
# CHECK-PROFILE: BOLT-INFO: skipping processing main per user request
# CHECK-PROFILE: BOLT-INFO: skipping processing warm per user request
# CHECK-PROFILE-NOT: BOLT-INFO: skipping processing hot per user request
# CHECK-PROFILE: BOLT-INFO: skipping processing cold per user request

## Without a profile all functions are processed.
# RUN: llvm-bolt %t.exe -o %t.null --lite-threshold-pct=100 -v=1 2>&1 \
# RUN:   | FileCheck %s --check-prefix=CHECK-NO-PROFILE

# CHECK-NO-PROFILE: BOLT-WARNING: ignoring -lite-threshold-pct: no profile data to rank
# CHECK-NO-PROFILE-NOT: BOLT-INFO: limiting processing
# CHECK-NO-PROFILE-NOT: BOLT-INFO: skipping processing

## The profile names no function of the binary. Lite mode skips all functions.
# RUN: llvm-bolt %t.exe -o %t.null --data %t.nomatch.fdata \
# RUN:   --lite-threshold-pct=100 -v=1 2>&1 \
# RUN:   | FileCheck %s --check-prefix=CHECK-NO-MATCH

# CHECK-NO-MATCH: BOLT-WARNING: ignoring -lite-threshold-pct: no profile data to rank
# CHECK-NO-MATCH-NOT: BOLT-INFO: limiting processing
# CHECK-NO-MATCH: BOLT-INFO: skipping processing main per user request
# CHECK-NO-MATCH: BOLT-INFO: skipping processing warm per user request
# CHECK-NO-MATCH: BOLT-INFO: skipping processing hot per user request
# CHECK-NO-MATCH: BOLT-INFO: skipping processing cold per user request

# FDATA_NOMATCH: 0 [unknown] 0 1 other 0 1 100

  .globl main
  .type main, %function
main:
# FDATA: 0 [unknown] 0 1 main 0 1 400
  .cfi_startproc
  callq warm
  callq hot
  retq
  .cfi_endproc
.size main, .-main

  .globl warm
  .type warm, %function
warm:
# FDATA: 0 [unknown] 0 1 warm 0 1 500
  .cfi_startproc
  retq
  .cfi_endproc
.size warm, .-warm

  .globl hot
  .type hot, %function
hot:
# FDATA: 0 [unknown] 0 1 hot 0 1 1500
  .cfi_startproc
  retq
  .cfi_endproc
.size hot, .-hot

  .globl cold
  .type cold, %function
cold:
  .cfi_startproc
  retq
  .cfi_endproc
.size cold, .-cold
