// RUN: mlir-opt %s -test-pdl-bytecode-pass -split-input-file | FileCheck %s

// Frozen pattern sets erase trivially dead ops before lowering PDL. An unused
// `pdl.result` must still require the result to exist.
module @patterns {
  pdl.pattern : benefit(1) {
    %types = pdl.types
    %root = pdl.operation "test.op" -> (%types : !pdl.range<type>)
    %second = pdl.result 1 of %root
    pdl.rewrite %root {
      %new = pdl.operation "test.matched" -> (%types : !pdl.range<type>)
      pdl.replace %root with %new
    }
  }
}

// CHECK-LABEL: test.unused_result
// CHECK: "test.op"() : () -> i32
// CHECK: "test.matched"() : () -> (i32, i32)
module @ir attributes { test.unused_result } {
  %0 = "test.op"() : () -> i32
  %1:2 = "test.op"() : () -> (i32, i32)
}

// -----

// Likewise for an unused `pdl.results` group past the end of the results.
module @patterns {
  pdl.pattern : benefit(1) {
    %types = pdl.types
    %root = pdl.operation "test.op" -> (%types : !pdl.range<type>)
    %rest = pdl.results 2 of %root -> !pdl.range<value>
    pdl.rewrite %root {
      %new = pdl.operation "test.matched" -> (%types : !pdl.range<type>)
      pdl.replace %root with %new
    }
  }
}

// CHECK-LABEL: test.unused_results
// CHECK: "test.op"() : () -> i32
// CHECK: "test.matched"() : () -> (i32, i32)
module @ir attributes { test.unused_results } {
  %0 = "test.op"() : () -> i32
  %1:2 = "test.op"() : () -> (i32, i32)
}
