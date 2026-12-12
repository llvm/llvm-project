// RUN: rm -rf %t && mkdir %t
// RUN: mlir-opt %s --split-input-file --mlir-generate-reproducer=%t/run.mlir -o %t/output.mlir
// RUN: mlir-opt %t/run.mlir -run-reproducer | FileCheck %s --check-prefix=FIRST
// RUN: mlir-opt %t/run.mlir.1 -run-reproducer | FileCheck %s --check-prefix=SECOND
// RUN: mlir-opt %t/run.mlir.2 -run-reproducer | FileCheck %s --check-prefix=THIRD

// A new invocation overwrites the file, but never the numbered files: the ones
// left by the previous invocation are kept.
// RUN: echo 'module @fresh {}' | mlir-opt --mlir-generate-reproducer=%t/run.mlir -o %t/fresh.mlir
// RUN: mlir-opt %t/run.mlir -run-reproducer | FileCheck %s --check-prefix=FRESH
// RUN: mlir-opt %t/run.mlir.1 -run-reproducer | FileCheck %s --check-prefix=SECOND

// Numbered files that already exist are skipped.
// RUN: echo 'stale' > %t/skip.mlir.1
// RUN: mlir-opt %s --split-input-file --mlir-generate-reproducer=%t/skip.mlir -o %t/skip-output.mlir
// RUN: FileCheck %s --check-prefix=STALE < %t/skip.mlir.1
// RUN: mlir-opt %t/skip.mlir -run-reproducer | FileCheck %s --check-prefix=FIRST
// RUN: mlir-opt %t/skip.mlir.2 -run-reproducer | FileCheck %s --check-prefix=SECOND
// RUN: mlir-opt %t/skip.mlir.3 -run-reproducer | FileCheck %s --check-prefix=THIRD

// Reproducers on stdout are separated by split markers.
// RUN: mlir-opt %s --split-input-file --mlir-generate-reproducer=- -o %t/output.mlir > %t/stdout.mlir
// RUN: FileCheck %s --check-prefix=STDOUT < %t/stdout.mlir
// RUN: mlir-opt %t/stdout.mlir --split-input-file -run-reproducer -o %t/replayed.mlir
// RUN: diff %t/output.mlir %t/replayed.mlir

// RUN: not mlir-opt %s --split-input-file --mlir-generate-reproducer=%t/missing/run.mlir 2>&1 | FileCheck %s --check-prefix=OPEN-ERROR
// RUN: not mlir-opt %s --split-input-file --mlir-generate-reproducer=%t 2>&1 | FileCheck %s --check-prefix=OPEN-DIR
// RUN: mlir-opt %s --split-input-file --test-pm-unregistered-pass --mlir-generate-reproducer=%t/unregistered.mlir -o %t/unregistered-output.mlir 2>&1 | FileCheck %s --check-prefix=PASS-WARNING
// RUN: FileCheck %s --check-prefix=UNREGISTERED < %t/unregistered.mlir

// FIRST: module @first
// FIRST-NOT: module @second
module @first {}

// -----

// SECOND: module @second
// SECOND-NOT: module @third
module @second {}

// -----

// THIRD: module @third
module @third {}

// FRESH-NOT: module @first
// FRESH: module @fresh
// STALE: stale
// STDOUT: module @first
// STDOUT: mlir_reproducer
// STDOUT: {{^// -+$}}
// STDOUT: module @second
// STDOUT: mlir_reproducer
// STDOUT: {{^// -+$}}
// STDOUT: module @third
// STDOUT: mlir_reproducer
// STDOUT-NOT: {{^// -+$}}
// OPEN-ERROR: error: failed to create output stream: cannot open output file '{{.*}}/missing/run.mlir'
// OPEN-DIR: error: failed to create output stream: cannot open output file
// PASS-WARNING: warning: reproducer may not replay: unregistered pass '{{.*}}TestUnregisteredPass{{.*}}'
// UNREGISTERED: pipeline: "builtin.module(builtin.module(unknown<{{.*}}TestUnregisteredPass{{.*}}>))"
