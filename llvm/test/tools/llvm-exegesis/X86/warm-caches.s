# REQUIRES: x86_64-linux

# Verify --warm-caches is rejected in inprocess mode.
# RUN: not llvm-exegesis -mtriple=x86_64-unknown-unknown -mode=latency \
# RUN:   -benchmark-phase=assemble-measured-code -snippets-file=%s \
# RUN:   -execution-mode=inprocess --warm-caches 2>&1 \
# RUN:   | FileCheck %s --check-prefix=CHECK-INPROCESS

# Verify --warm-caches emits rep movsq immediately after mmap.
# RUN: llvm-exegesis -mtriple=x86_64-unknown-unknown -mode=latency \
# RUN:   -benchmark-phase=assemble-measured-code -snippets-file=%s \
# RUN:   -execution-mode=subprocess --warm-caches --dump-object-to-disk=%t.warm.o
# RUN: llvm-objdump -d %t.warm.o | FileCheck %s --check-prefix=CHECK-WARM

# Verify without --warm-caches, rep movsq is not emitted.
# RUN: llvm-exegesis -mtriple=x86_64-unknown-unknown -mode=latency \
# RUN:   -benchmark-phase=assemble-measured-code -snippets-file=%s \
# RUN:   -execution-mode=subprocess --dump-object-to-disk=%t.nowarm.o
# RUN: llvm-objdump -d %t.nowarm.o | FileCheck %s --check-prefix=CHECK-NOWARM

# CHECK-INPROCESS: --warm-caches is only supported in the subprocess execution mode.

# CHECK-WARM: movabsq $0x100000, %rdi
# CHECK-WARM-NEXT: movabsq $0x1000, %rsi
# CHECK-WARM: movabsq $0x9, %rax
# CHECK-WARM-NEXT: syscall
# CHECK-WARM-NEXT: movabsq $0x100000, %rdi
# CHECK-WARM-NEXT: movabsq $0x100000, %rsi
# CHECK-WARM-NEXT: movabsq $0x200, %rcx
# CHECK-WARM-NEXT: rep movsq (%rsi), %es:(%rdi)

# CHECK-NOWARM: movabsq $0x100000, %rdi
# CHECK-NOWARM-NEXT: movabsq $0x1000, %rsi
# CHECK-NOWARM: movabsq $0x9, %rax
# CHECK-NOWARM-NEXT: syscall
# CHECK-NOWARM-NOT: rep movsq

# LLVM-EXEGESIS-MEM-DEF test1 4096 2147483647
# LLVM-EXEGESIS-MEM-MAP test1 1048576

movq $28830772901997923, %rax
movq (%rax), %rdi
