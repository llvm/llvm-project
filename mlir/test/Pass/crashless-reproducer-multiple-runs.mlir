// RUN: rm -rf %t && mkdir %t
// RUN: mlir-opt %s --split-input-file --mlir-generate-reproducer=%t/run.mlir -o %t/output.mlir
// RUN: mlir-opt %t/run.mlir -run-reproducer | FileCheck %s --check-prefix=FIRST
// RUN: mlir-opt %t/run.mlir.1 -run-reproducer | FileCheck %s --check-prefix=SECOND
// RUN: echo 'module @fresh {}' | mlir-opt --mlir-generate-reproducer=%t/run.mlir -o %t/fresh.mlir
// RUN: mlir-opt %t/run.mlir -run-reproducer | FileCheck %s --check-prefix=FRESH
// RUN: mlir-opt %t/run.mlir.1 -run-reproducer | FileCheck %s --check-prefix=SECOND
// RUN: mlir-opt %s --split-input-file --mlir-generate-reproducer=- -o %t/output.mlir > %t/stdout.mlir
// RUN: mlir-opt %t/stdout.mlir --split-input-file -run-reproducer -o %t/replayed.mlir
// RUN: diff %t/output.mlir %t/replayed.mlir
// RUN: not mlir-opt %s --split-input-file --mlir-generate-reproducer=%t/missing/run.mlir 2>&1 | FileCheck %s --check-prefix=OPEN-ERROR
// RUN: not mlir-opt %s --split-input-file --mlir-generate-reproducer=%t 2>&1 | FileCheck %s --check-prefix=OPEN-DIR
// RUN: mlir-opt %s --split-input-file --test-pm-unregistered-pass --mlir-generate-reproducer=%t/unregistered.mlir -o %t/unregistered-output.mlir 2>&1 | FileCheck %s --check-prefix=PASS-WARNING
// RUN: FileCheck %s --check-prefix=UNREGISTERED < %t/unregistered.mlir

// FIRST: module @first
module @first {}

// -----

// SECOND: module @second
module @second {}

// FRESH: module @fresh
// OPEN-ERROR: error: failed to create output stream: cannot open output file '{{.*}}/missing/run.mlir'
// OPEN-DIR: error: failed to create output stream: cannot open output file
// PASS-WARNING: warning: reproducer may not replay: unregistered pass '{{.*}}TestUnregisteredPass{{.*}}'
// UNREGISTERED: pipeline: "builtin.module(builtin.module(unknown<{{.*}}TestUnregisteredPass{{.*}}>))"
