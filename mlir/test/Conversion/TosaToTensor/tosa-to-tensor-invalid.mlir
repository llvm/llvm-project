// RUN: mlir-opt --split-input-file -pass-pipeline="builtin.module(func.func(tosa-to-tensor))" %s -verify-diagnostics

// CHECK-LABEL:  @slice_resultType_unranked
func.func @slice_resultType_unranked(%arg0: tensor<?xf32>) -> (tensor<*xf32>) {
  %size = tosa.const_shape values(dense<2> : tensor<1xindex>) : () -> !tosa.shape<1>
  %start = tosa.const_shape values(dense<0> : tensor<1xindex>) : () -> !tosa.shape<1>
  // expected-error@+1 {{failed to legalize operation 'tosa.slice'}}
  %2 = tosa.slice %arg0, %start, %size : (tensor<?xf32>, !tosa.shape<1>, !tosa.shape<1>) -> tensor<*xf32>
  return %2 : tensor<*xf32>
}

// -----

func.func @reshape_unsupported_shape_op(%arg0: tensor<?xf32>) -> tensor<?xf32> {
  %dim = tosa.dim %arg0 axis(0) : (tensor<?xf32>) -> !tosa.shape<1>
  // expected-error@+1 {{failed to legalize operation 'tosa.exp2_shape'}}
  %shape = tosa.exp2_shape %dim : (!tosa.shape<1>) -> !tosa.shape<1>
  %0 = tosa.reshape %arg0, %shape : (tensor<?xf32>, !tosa.shape<1>) -> tensor<?xf32>
  return %0 : tensor<?xf32>
}

// -----

func.func @reshape_infer_dim_of_dynamic_shape(%arg0: tensor<?x4xf32>) -> tensor<?x?xf32> {
  %dim = tosa.dim %arg0 axis(0) : (tensor<?x4xf32>) -> !tosa.shape<1>
  %infer = tosa.const_shape values(dense<-1> : tensor<1xindex>) : () -> !tosa.shape<1>
  %shape = tosa.concat_shape %dim, %infer : (!tosa.shape<1>, !tosa.shape<1>) -> !tosa.shape<2>
  // expected-error@+1 {{failed to legalize operation 'tosa.reshape'}}
  %0 = tosa.reshape %arg0, %shape : (tensor<?x4xf32>, !tosa.shape<2>) -> tensor<?x?xf32>
  return %0 : tensor<?x?xf32>
}
