// Verify that an option that sets a module flag replaces the flag in MLIR
// input instead of adding a second entry with the same key.

// REQUIRES: x86-registered-target

// RUN: %flang_fc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o - \
// RUN:   | FileCheck %s --check-prefix=INPUT
// RUN: %flang_fc1 -triple x86_64-unknown-linux-gnu -emit-llvm \
// RUN:   -funwind-tables=2 -mframe-pointer=all -mrelocation-model pic \
// RUN:   -pic-level 2 -pic-is-pie -mcmodel=medium %s -o - \
// RUN:   | FileCheck %s --check-prefix=OPTS \
// RUN:     --implicit-check-not='!"uwtable", i32 1}' \
// RUN:     --implicit-check-not='!"frame-pointer", i32 1}' \
// RUN:     --implicit-check-not='!"PIC Level", i32 1}' \
// RUN:     --implicit-check-not='!"PIE Level", i32 1}' \
// RUN:     --implicit-check-not='!"Code Model", i32 2}'

module {
  // INPUT-DAG: !{i32 7, !"uwtable", i32 1}
  // INPUT-DAG: !{i32 7, !"frame-pointer", i32 1}
  // INPUT-DAG: !{i32 8, !"PIC Level", i32 1}
  // INPUT-DAG: !{i32 7, !"PIE Level", i32 1}
  // INPUT-DAG: !{i32 1, !"Code Model", i32 2}
  // INPUT-DAG: !{i32 2, !"unrelated", i32 7}
  // OPTS-DAG: !{i32 7, !"uwtable", i32 2}
  // OPTS-DAG: !{i32 7, !"frame-pointer", i32 2}
  // OPTS-DAG: !{i32 8, !"PIC Level", i32 2}
  // OPTS-DAG: !{i32 7, !"PIE Level", i32 2}
  // OPTS-DAG: !{i32 1, !"Code Model", i32 3}
  // OPTS-DAG: !{i32 2, !"unrelated", i32 7}
  llvm.module_flags [#llvm.mlir.module_flag<max, "uwtable", 1 : i32>,
                     #llvm.mlir.module_flag<max, "frame-pointer", 1 : i32>,
                     #llvm.mlir.module_flag<min, "PIC Level", 1 : i32>,
                     #llvm.mlir.module_flag<max, "PIE Level", 1 : i32>,
                     #llvm.mlir.module_flag<error, "Code Model", 2 : i32>,
                     #llvm.mlir.module_flag<warning, "unrelated", 7 : i32>]
  func.func @test() {
    return
  }
}
