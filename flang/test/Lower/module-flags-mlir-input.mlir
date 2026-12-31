// Verify that an option that sets a module flag replaces the flag in MLIR
// input instead of adding a second entry with the same key.

// The flags are set in the translation to LLVM IR, so the test checks LLVM IR.

// RUN: %flang_fc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefix=INPUT
// RUN: %flang_fc1 -triple x86_64-unknown-linux-gnu -emit-llvm \
// RUN:   -funwind-tables=2 -mframe-pointer=all -mrelocation-model pic \
// RUN:   -pic-level 2 -pic-is-pie -mcmodel=medium \
// RUN:   -mlarge-data-threshold=200 -fno-plt %s -o - \
// RUN:   | FileCheck %s --check-prefix=OPTS \
// RUN:     --implicit-check-not='!"uwtable", i32 1}' \
// RUN:     --implicit-check-not='!"frame-pointer", i32 1}' \
// RUN:     --implicit-check-not='!"PIC Level", i32 1}' \
// RUN:     --implicit-check-not='!"PIE Level", i32 1}' \
// RUN:     --implicit-check-not='!"Code Model", i32 2}' \
// RUN:     --implicit-check-not='!"Large Data Threshold", i32 100}'

// An option that sets the same value as the input yields the same metadata
// node, so the duplicate shows only in the length of the flags list.
// INPUT: !llvm.module.flags = {{!\{(![0-9]+, ){12}![0-9]+\}$}}
// OPTS: !llvm.module.flags = {{!\{(![0-9]+, ){12}![0-9]+\}$}}

module {
  // INPUT-DAG: !{i32 7, !"uwtable", i32 1}
  // INPUT-DAG: !{i32 7, !"frame-pointer", i32 1}
  // INPUT-DAG: !{i32 8, !"PIC Level", i32 1}
  // INPUT-DAG: !{i32 7, !"PIE Level", i32 1}
  // INPUT-DAG: !{i32 1, !"Code Model", i32 2}
  // INPUT-DAG: !{i32 1, !"Large Data Threshold", i32 100}
  // INPUT-DAG: !{i32 7, !"RtLibUseGOT", i32 1}
  // INPUT-DAG: !{i32 2, !"unrelated", i32 7}
  // INPUT-DAG: !{i32 2, !"required-a", !"x"}
  // INPUT-DAG: !{i32 2, !"required-b", !"y"}
  // INPUT-DAG: !{i32 3, !"check", ![[REQ_A:[0-9]+]]}
  // INPUT-DAG: !{i32 3, !"check", ![[REQ_B:[0-9]+]]}
  // INPUT-DAG: ![[REQ_A]] = !{!"required-a", !"x"}
  // INPUT-DAG: ![[REQ_B]] = !{!"required-b", !"y"}
  // OPTS-DAG: !{i32 7, !"uwtable", i32 2}
  // OPTS-DAG: !{i32 7, !"frame-pointer", i32 2}
  // OPTS-DAG: !{i32 8, !"PIC Level", i32 2}
  // OPTS-DAG: !{i32 7, !"PIE Level", i32 2}
  // OPTS-DAG: !{i32 1, !"Code Model", i32 3}
  // OPTS-DAG: !{i32 1, !"Large Data Threshold", i64 200}
  // OPTS-DAG: !{i32 7, !"RtLibUseGOT", i32 1}
  // OPTS-DAG: !{i32 2, !"unrelated", i32 7}
  // OPTS-DAG: !{i32 2, !"required-a", !"x"}
  // OPTS-DAG: !{i32 2, !"required-b", !"y"}
  // OPTS-DAG: !{i32 3, !"check", ![[REQ_A:[0-9]+]]}
  // OPTS-DAG: !{i32 3, !"check", ![[REQ_B:[0-9]+]]}
  // OPTS-DAG: ![[REQ_A]] = !{!"required-a", !"x"}
  // OPTS-DAG: ![[REQ_B]] = !{!"required-b", !"y"}
  // Entries with the require behavior may repeat a key, so both "check"
  // entries are kept.
  llvm.module_flags [#llvm.mlir.module_flag<max, "uwtable", 1 : i32>,
                     #llvm.mlir.module_flag<max, "frame-pointer", 1 : i32>,
                     #llvm.mlir.module_flag<min, "PIC Level", 1 : i32>,
                     #llvm.mlir.module_flag<max, "PIE Level", 1 : i32>,
                     #llvm.mlir.module_flag<error, "Code Model", 2 : i32>,
                     #llvm.mlir.module_flag<error, "Large Data Threshold", 100 : i32>,
                     #llvm.mlir.module_flag<max, "RtLibUseGOT", 1 : i32>,
                     #llvm.mlir.module_flag<warning, "unrelated", 7 : i32>,
                     #llvm.mlir.module_flag<warning, "required-a", "x">,
                     #llvm.mlir.module_flag<warning, "required-b", "y">,
                     #llvm.mlir.module_flag<require, "check", ["required-a", "x"]>,
                     #llvm.mlir.module_flag<require, "check", ["required-b", "y"]>]
  func.func @test() {
    return
  }
}
