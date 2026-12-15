// BPF has no profiling runtime, so -fprofile-instr-generate, whose counters are
// read back out of a BPF map, is the only supported instrumentation.

// RUN: %clang -### --target=bpf -g -fprofile-instr-generate -fcoverage-mapping \
// RUN:   -c %s 2>&1 | FileCheck %s --check-prefix=OK
// OK-NOT: error:
// OK: "-fprofile-instrument=clang"
// OK-SAME: "-fcoverage-mapping"

// RUN: not %clang -### --target=bpf -fprofile-generate -c %s 2>&1 \
// RUN:   | FileCheck %s -DOPT=-fprofile-generate
// RUN: not %clang -### --target=bpf -fprofile-generate=dir -c %s 2>&1 \
// RUN:   | FileCheck %s -DOPT=-fprofile-generate=
// RUN: not %clang -### --target=bpf -fcs-profile-generate -c %s 2>&1 \
// RUN:   | FileCheck %s -DOPT=-fcs-profile-generate
// RUN: not %clang -### --target=bpf -fprofile-generate-cold-function-coverage \
// RUN:   -c %s 2>&1 \
// RUN:   | FileCheck %s -DOPT=-fprofile-generate-cold-function-coverage
// RUN: not %clang -### --target=bpf -fprofile-instr-generate -fcoverage-mapping \
// RUN:   -fcoverage-mcdc -c %s 2>&1 | FileCheck %s -DOPT=-fcoverage-mcdc
// RUN: not %clang -### --target=bpf -fprofile-instr-generate \
// RUN:   -fprofile-continuous -c %s 2>&1 \
// RUN:   | FileCheck %s -DOPT=-fprofile-continuous
// CHECK: error: unsupported option '[[OPT]]' for target 'bpf'

// RUN: %clang -### --target=bpf -fprofile-instr-generate -fcoverage-mapping \
// RUN:   -fcoverage-mcdc -fno-coverage-mcdc -c %s 2>&1 \
// RUN:   | FileCheck %s --check-prefix=OK
