// RUN: fir-opt --pass-pipeline="builtin.module(func.func(acc-parallel-dim-assignment))" %s --verify-diagnostics

// The explicitly assigned block dimensions conflict: block_x must be on the
// innermost loop, not both loops.
func.func @conflicting_nested_dimensions() {
  %blockX = acc.par_width par_dim(#acc.par_dim<block_x>)
  // expected-error@+1 {{assigned parallel dimensions conflict with nested structure}}
  acc.compute_region launch(%arg0 = %blockX) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    scf.parallel (%j) = (%c0) to (%c32) step (%c1) {
      scf.parallel (%i) = (%c0) to (%c32) step (%c1) {
        scf.reduce
      } {acc.par_dims = #acc<par_dims[block_x]>}
      scf.reduce
    } {acc.par_dims = #acc<par_dims[block_x]>}
    acc.yield
  } <{origin = "cuf.kernel", par_mapping = #acc.par_mapping<explicit>}>
  return
}
