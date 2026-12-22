// RUN: mlir-opt --split-input-file --tosa-to-scf %s -verify-diagnostics -o -

// CHECK-LABEL: @scatter_unranked
func.func @scatter_unranked(%v: tensor<*xi32>, %idx: tensor<*xi32>, %inp: tensor<*xi32>) -> tensor<*xi32> {
  // expected-error @+1 {{failed to legalize operation 'tosa.scatter' that was explicitly marked illegal}}
  %0 = tosa.scatter %v, %idx, %inp
      : (tensor<*xi32>, tensor<*xi32>, tensor<*xi32>) -> tensor<*xi32>
  return %0 : tensor<*xi32>
}

// -----

func.func @while_incompatible_cond_body(%x: tensor<?xi32>) -> tensor<?xi32> {
  // expected-error @+1 {{failed to legalize operation 'tosa.while_loop' that was explicitly marked illegal}}
  %0 = "tosa.while_loop"(%x) ({
  ^bb0(%v: tensor<1xi32>):
    %c = "tosa.const"() <{values = dense<false> : tensor<i1>}> : () -> tensor<i1>
    tosa.yield %c : tensor<i1>
  }, {
  ^bb0(%v: tensor<2xi32>):
    tosa.yield %v : tensor<2xi32>
  }) : (tensor<?xi32>) -> tensor<?xi32>
  return %0 : tensor<?xi32>
}
