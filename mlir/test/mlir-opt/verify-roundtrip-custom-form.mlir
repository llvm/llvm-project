// RUN: mlir-opt %s --split-input-file --verify-roundtrip-custom-form -o /dev/null

// A custom form that prints everything round-trips with its locations.
func.func @clean(%a: f32 loc("a":1:1), %b: f32 loc("b":1:1)) -> f32 {
  %0 = arith.addf %a, %b : f32 loc("add":1:1)
  scf.execute_region {
    scf.yield loc("yield":1:1)
  } loc("region":1:1)
  return %0 : f32 loc("ret":1:1)
} loc("func":1:1)
