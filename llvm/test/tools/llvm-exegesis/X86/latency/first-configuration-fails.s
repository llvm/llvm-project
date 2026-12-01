# REQUIRES: exegesis-can-execute-x86_64, x86_64-linux

# RUN: llvm-exegesis -mtriple=x86_64-unknown-unknown -mode=latency -snippets-file=%s --use-dummy-perf-counters --min-instructions=20 --repetition-mode=min | FileCheck %s

# The min repetition mode runs the snippet duplicated and then in a loop. R8 is
# the loop counter: the division by zero only happens in the first run. Check
# that we report it and do not aggregate the results of the second run.

# CHECK: measurements:    []
# CHECK: error:           'snippet crashed while running: Floating point exception'

# LLVM-EXEGESIS-DEFREG R8 0
# LLVM-EXEGESIS-DEFREG RAX 0
# LLVM-EXEGESIS-DEFREG RDX 0
divq %r8
