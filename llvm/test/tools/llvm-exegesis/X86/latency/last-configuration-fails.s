# REQUIRES: exegesis-can-execute-x86_64, x86_64-linux

# RUN: llvm-exegesis -mtriple=x86_64-unknown-unknown -mode=latency -snippets-file=%s --use-dummy-perf-counters --min-instructions=20 --repetition-mode=middle-half-duplicate | FileCheck %s
# RUN: llvm-exegesis -mtriple=x86_64-unknown-unknown -mode=latency -snippets-file=%s --use-dummy-perf-counters --min-instructions=20 --repetition-mode=middle-half-loop | FileCheck %s

# The middle-half repetition modes run the snippet 10 times and then 20 times.
# RCX starts at 16: the division by zero only happens in the second run. Check
# that we report it.

# CHECK: measurements:    []
# CHECK: error:           'snippet crashed while running: Floating point exception'

# LLVM-EXEGESIS-DEFREG RCX 10
# LLVM-EXEGESIS-DEFREG RAX 0
# LLVM-EXEGESIS-DEFREG RDX 0
decq %rcx
divq %rcx
