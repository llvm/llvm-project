// RUN: mlir-opt -split-input-file -convert-pdl-to-pdl-interp -verify-diagnostics %s

// Block argument edges lead only from the op holding the block to the users of
// its arguments. Each outer op reaches the root, but neither reaches the other.
// expected-error@below {{no root can reach every operation in the pattern}}
// expected-note@below {{use `in %block` on operations nested in a region}}
pdl.pattern : benefit(1) {
  %outer0 = pdl.operation
  %r0 = pdl.region 0 of %outer0
  %b0 = pdl.block 0 of %r0
  %arg0 = pdl.block_arg 0 of %b0
  %outer1 = pdl.operation
  %r1 = pdl.region 0 of %outer1
  %b1 = pdl.block 0 of %r1
  %arg1 = pdl.block_arg 0 of %b1
  %root = pdl.operation "test.op"(%arg0, %arg1 : !pdl.value, !pdl.value)
  pdl.rewrite %root with "rewriter"
}
