// Ops created without a location are reported against the pass, once per
// function, with and without threading.
// RUN: mlir-opt %s --mlir-check-locations -o /dev/null 2>&1 \
// RUN:   -pass-pipeline='builtin.module(func.func(test-pass-create-unknown-loc{kind=op}))' \
// RUN:   | FileCheck %s --check-prefix=OP
// RUN: mlir-opt %s --mlir-check-locations --mlir-disable-threading -o /dev/null 2>&1 \
// RUN:   -pass-pipeline='builtin.module(func.func(test-pass-create-unknown-loc{kind=op}))' \
// RUN:   | FileCheck %s --check-prefix=OP

// OP-DAG: location-check.mlir:[[@LINE+3]]:1: remark: location check: pass 'test-pass-create-unknown-loc' introduced 1 operation(s) and 0 block argument(s) with unknown location; first: 'test.one_region_op' in 'func.func'
// OP-DAG: location-check.mlir:[[@LINE+6]]:1: remark: location check: pass 'test-pass-create-unknown-loc' introduced 1 operation(s) and 0 block argument(s) with unknown location; first: 'test.one_region_op' in 'func.func'
// OP-NOT: location check
func.func @foo() {
  return
}

func.func @bar() {
  return
}

// Block arguments without a location are reported too.
// RUN: mlir-opt %s --mlir-check-locations -o /dev/null 2>&1 \
// RUN:   -pass-pipeline='builtin.module(func.func(test-pass-create-unknown-loc{kind=block-arg}))' \
// RUN:   | FileCheck %s --check-prefix=ARG
// ARG-COUNT-2: remark: location check: pass 'test-pass-create-unknown-loc' introduced 0 operation(s) and 1 block argument(s) with unknown location; first: a block argument in 'test.one_region_op'
// ARG-NOT: location check

// A pass that keeps locations is not reported.
// RUN: mlir-opt %s --mlir-check-locations -o /dev/null 2>&1 \
// RUN:   -pass-pipeline='builtin.module(func.func(test-pass-create-unknown-loc{kind=known}))' \
// RUN:   | FileCheck %s --check-prefix=CLEAN --allow-empty
// CLEAN-NOT: location check

// Constants are skipped by default.
// RUN: mlir-opt %s --mlir-check-locations -o /dev/null 2>&1 \
// RUN:   -pass-pipeline='builtin.module(func.func(test-pass-create-unknown-loc{kind=constant}))' \
// RUN:   | FileCheck %s --check-prefix=CLEAN --allow-empty
// RUN: mlir-opt %s --mlir-check-locations --mlir-check-locations-include-constants \
// RUN:   -pass-pipeline='builtin.module(func.func(test-pass-create-unknown-loc{kind=constant}))' \
// RUN:   -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONST
// CONST-COUNT-2: remark: location check: pass 'test-pass-create-unknown-loc' introduced 1 operation(s) and 0 block argument(s) with unknown location; first: 'test.constant' in 'func.func'

// JSON lines, without diagnostics.
// RUN: rm -f %t.json
// RUN: mlir-opt %s --mlir-check-locations-json=%t.json -o /dev/null 2>&1 \
// RUN:   -pass-pipeline='builtin.module(func.func(test-pass-create-unknown-loc{kind=op}))' \
// RUN:   | FileCheck %s --check-prefix=CLEAN --allow-empty
// RUN: FileCheck %s --check-prefix=JSON < %t.json
// JSON-COUNT-2: {"phase":"pass","pass":"test-pass-create-unknown-loc","anchor":"func.func","ops":1,"block_args":0,"unknown_before":0,"first_op":"test.one_region_op","first_parent":"func.func","loc":"{{.*}}location-check.mlir{{.*}}","input":"{{.*}}location-check.mlir"}
