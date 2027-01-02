// RUN: mlir-opt -split-input-file -verify-diagnostics %s


func.func @no_loop() {
  // expected-error@+1 {{'omp.reverse' op must apply to exactly one loop}}
  omp.reverse <-()

  return
}

// -----

func.func @two_loops(%tc1 : i32, %tc2 : i32) {
  %canonloop1 = omp.new_cli
  %canonloop2 = omp.new_cli
  omp.canonical_loop(%canonloop1) %iv1 : i32 in range(%tc1) {
    omp.canonical_loop(%canonloop2) %iv2 : i32 in range(%tc2) {
      omp.terminator
    }
    omp.terminator
  }

  // expected-error@+1 {{'omp.reverse' op must apply to exactly one loop}}
  omp.reverse <-(%canonloop1, %canonloop2)

  return
}

// -----

func.func @two_generatees(%tc : i32) {
  %canonloop = omp.new_cli
  %reversed1 = omp.new_cli
  %reversed2 = omp.new_cli
  omp.canonical_loop(%canonloop) %iv : i32 in range(%tc) {
    omp.terminator
  }

  // expected-error@+1 {{'omp.reverse' op must generate at most one loop}}
  omp.reverse (%reversed1, %reversed2) <-(%canonloop)

  return
}

// -----

func.func @missing_generator() {
  // expected-error@+1 {{'omp.new_cli' op CLI has no generator}}
  %canonloop = omp.new_cli

  // expected-note@+1 {{see consumer here: "omp.reverse"(%0) <{operandSegmentSizes = array<i32: 0, 1>}> : (!omp.cli) -> ()}}
  omp.reverse <-(%canonloop)

  return
}
