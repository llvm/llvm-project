// RUN: mlir-opt %s -split-input-file -verify-diagnostics --tosa-attach-target="specification_version=1.0 profiles=pro_int,pro_fp" --tosa-validate="strict-op-spec-alignment"

func.func @test_concat_i16(%arg0: tensor<13x21x3xi16>, %arg1: tensor<13x21x3xi16>) -> tensor<26x21x3xi16> {
  // expected-error@+1 {{'tosa.concat' op illegal: requires specification version compatible with 1.1.draft (got 1.0) OR requires any of [int16] profiles/extensions to be specified in the target environment}}
  %0 = tosa.concat %arg0, %arg1 axis(0) : (tensor<13x21x3xi16>, tensor<13x21x3xi16>) -> tensor<26x21x3xi16>
  return %0 : tensor<26x21x3xi16>
}
