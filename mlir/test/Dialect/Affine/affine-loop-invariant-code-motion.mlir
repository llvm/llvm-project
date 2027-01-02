// RUN: mlir-opt %s -affine-loop-invariant-code-motion -split-input-file | FileCheck %s

func.func @nested_loops_both_having_invariant_code() {
  %m = memref.alloc() : memref<10xf32>
  %cf7 = arith.constant 7.0 : f32
  %cf8 = arith.constant 8.0 : f32

  affine.for %arg0 = 0 to 10 {
    %v0 = arith.addf %cf7, %cf8 : f32
    affine.for %arg1 = 0 to 10 {
      affine.store %v0, %m[%arg0] : memref<10xf32>
    }
  }

  // CHECK: memref.alloc() : memref<10xf32>
  // CHECK-NEXT: %[[cst:.*]] = arith.constant 7.000000e+00 : f32
  // CHECK-NEXT: %[[cst_0:.*]] = arith.constant 8.000000e+00 : f32
  // CHECK-NEXT: arith.addf %[[cst]], %[[cst_0]] : f32
  // CHECK-NEXT: affine.for %{{.*}} = 0 to 10 {
  // CHECK-NEXT: }
  // CHECK-NEXT: affine.for %{{.*}} = 0 to 10 {
  // CHECK-NEXT: affine.store

  return
}

// -----

// The store-load forwarding can see through affine apply's since it relies on
// dependence information.
// CHECK-LABEL: func @store_affine_apply
func.func @store_affine_apply() -> memref<10xf32> {
  %cf7 = arith.constant 7.0 : f32
  %m = memref.alloc() : memref<10xf32>
  affine.for %arg0 = 0 to 10 {
      %t0 = affine.apply affine_map<(d1) -> (d1 + 1)>(%arg0)
      affine.store %cf7, %m[%t0] : memref<10xf32>
  }
  return %m : memref<10xf32>
// CHECK:       %[[cst:.*]] = arith.constant 7.000000e+00 : f32
// CHECK-NEXT:  %[[VAR_0:.*]] = memref.alloc() : memref<10xf32>
// CHECK-NEXT:  affine.for %{{.*}} = 0 to 10 {
// CHECK-NEXT:      affine.apply
// CHECK-NEXT:      affine.store %[[cst]]
// CHECK-NEXT:  }
// CHECK-NEXT:  return %[[VAR_0]]  : memref<10xf32>
}

// -----

func.func @nested_loops_code_invariant_to_both() {
  %m = memref.alloc() : memref<10xf32>
  %cf7 = arith.constant 7.0 : f32
  %cf8 = arith.constant 8.0 : f32

  affine.for %arg0 = 0 to 10 {
    affine.for %arg1 = 0 to 10 {
      %v0 = arith.addf %cf7, %cf8 : f32
    }
  }

  // CHECK: memref.alloc() : memref<10xf32>
  // CHECK-NEXT: %[[cst:.*]] = arith.constant 7.000000e+00 : f32
  // CHECK-NEXT: %[[cst_0:.*]] = arith.constant 8.000000e+00 : f32
  // CHECK-NEXT: arith.addf %[[cst]], %[[cst_0]] : f32

  return
}

// -----

// CHECK-LABEL: func @nested_loops_inner_loops_invariant_to_outermost_loop
func.func @nested_loops_inner_loops_invariant_to_outermost_loop(%m : memref<10xindex>) {
  affine.for %arg0 = 0 to 20 {
    affine.for %arg1 = 0 to 30 {
      %v0 = affine.for %arg2 = 0 to 10 iter_args (%prevAccum = %arg1) -> index {
        %v1 = affine.load %m[%arg2] : memref<10xindex>
        %newAccum = arith.addi %prevAccum, %v1 : index
        affine.yield %newAccum : index
      }
    }
  }

  // CHECK:      affine.for %{{.*}} = 0 to 30 {
  // CHECK-NEXT:   %{{.*}}  = affine.for %{{.*}}  = 0 to 10 iter_args(%{{.*}} = %{{.*}}) -> (index) {
  // CHECK-NEXT:     %{{.*}}  = affine.load %{{.*}}[%{{.*}}  : memref<10xindex>
  // CHECK-NEXT:     %{{.*}}  = arith.addi %{{.*}}, %{{.*}} : index
  // CHECK-NEXT:     affine.yield %{{.*}} : index
  // CHECK-NEXT:   }
  // CHECK-NEXT: }
  // CHECK-NEXT: affine.for %{{.*}} = 0 to 20 {
  // CHECK-NEXT: }

  return
}

// -----

func.func @single_loop_nothing_invariant() {
  %m1 = memref.alloc() : memref<10xf32>
  %m2 = memref.alloc() : memref<11xf32>
  affine.for %arg0 = 0 to 10 {
    %v0 = affine.load %m1[%arg0] : memref<10xf32>
    %v1 = affine.load %m2[%arg0] : memref<11xf32>
    %v2 = arith.addf %v0, %v1 : f32
    affine.store %v2, %m1[%arg0] : memref<10xf32>
  }

  // CHECK: memref.alloc() : memref<10xf32>
  // CHECK-NEXT: memref.alloc() : memref<11xf32>
  // CHECK-NEXT: affine.for %{{.*}} = 0 to 10 {
  // CHECK-NEXT: affine.load %{{.*}} : memref<10xf32>
  // CHECK-NEXT: affine.load %{{.*}} : memref<11xf32>
  // CHECK-NEXT: arith.addf
  // CHECK-NEXT: affine.store %{{.*}} : memref<10xf32>

  return
}

// -----

func.func @invariant_code_inside_affine_if() {
  %m = memref.alloc() : memref<10xf32>
  %cf8 = arith.constant 8.0 : f32

  affine.for %arg0 = 0 to 10 {
    %t0 = affine.apply affine_map<(d1) -> (d1 + 1)>(%arg0)
    affine.if affine_set<(d0, d1) : (d1 - d0 >= 0)> (%arg0, %t0) {
        %cf9 = arith.addf %cf8, %cf8 : f32
        affine.store %cf9, %m[%arg0] : memref<10xf32>

    }
  }

  // CHECK: memref.alloc() : memref<10xf32>
  // CHECK-NEXT: %[[cst:.*]] = arith.constant 8.000000e+00 : f32
  // CHECK-NEXT: %[[add:.*]] = arith.addf %[[cst]], %[[cst]] : f32
  // CHECK-NEXT: affine.for %{{.*}} = 0 to 10 {
  // CHECK-NEXT: affine.apply #map{{[0-9]*}}(%arg0)
  // CHECK-NEXT: affine.if
  // CHECK-NEXT: affine.store %[[add]]
  // CHECK-NEXT: }


  return
}

// -----

func.func @dependent_stores() {
  %m = memref.alloc() : memref<10xf32>
  %cf7 = arith.constant 7.0 : f32
  %cf8 = arith.constant 8.0 : f32

  affine.for %arg0 = 0 to 10 {
    %v0 = arith.addf %cf7, %cf8 : f32
    affine.for %arg1 = 0 to 10 {
      %v1 = arith.mulf %cf7, %cf7 : f32
      affine.store %v1, %m[%arg1] : memref<10xf32>
      affine.store %v0, %m[%arg0] : memref<10xf32>
    }
  }

  // CHECK: memref.alloc() : memref<10xf32>
  // CHECK-NEXT: %[[cst:.*]] = arith.constant 7.000000e+00 : f32
  // CHECK-NEXT: %[[cst_0:.*]] = arith.constant 8.000000e+00 : f32
  // CHECK-NEXT: arith.addf %[[cst]], %[[cst_0]] : f32
  // CHECK-NEXT: %[[mul:.*]] = arith.mulf %[[cst]], %[[cst]] : f32
  // CHECK-NEXT: affine.for %{{.*}} = 0 to 10 {

  // CHECK-NEXT: affine.for %{{.*}} = 0 to 10 {
  // CHECK-NEXT:   affine.store %[[mul]]
  // CHECK-NEXT:   affine.store

  return
}

// -----

func.func @independent_stores() {
  %m = memref.alloc() : memref<10xf32>
  %cf7 = arith.constant 7.0 : f32
  %cf8 = arith.constant 8.0 : f32

  affine.for %arg0 = 0 to 10 {
    %v0 = arith.addf %cf7, %cf8 : f32
    affine.for %arg1 = 0 to 10 {
      %v1 = arith.mulf %cf7, %cf7 : f32
      affine.store %v0, %m[%arg0] : memref<10xf32>
      affine.store %v1, %m[%arg1] : memref<10xf32>
    }
  }

  // CHECK: memref.alloc() : memref<10xf32>
  // CHECK-NEXT: %[[cst:.*]] = arith.constant 7.000000e+00 : f32
  // CHECK-NEXT: %[[cst_0:.*]] = arith.constant 8.000000e+00 : f32
  // CHECK-NEXT: %[[add:.*]] = arith.addf %[[cst]], %[[cst_0]] : f32
  // CHECK-NEXT: %[[mul:.*]] = arith.mulf %[[cst]], %[[cst]] : f32
  // CHECK-NEXT: affine.for %{{.*}} = 0 to 10 {
  // CHECK-NEXT:   affine.for %{{.*}} = 0 to 10 {
  // CHECK-NEXT:     affine.store %[[add]]
  // CHECK-NEXT:     affine.store %[[mul]]
  // CHECK-NEXT:    }

  return
}

// -----

func.func @load_dependent_store() {
  %m = memref.alloc() : memref<10xf32>
  %cf7 = arith.constant 7.0 : f32
  %cf8 = arith.constant 8.0 : f32

  affine.for %arg0 = 0 to 10 {
    %v0 = arith.addf %cf7, %cf8 : f32
    affine.for %arg1 = 0 to 10 {
      %v1 = arith.addf %cf7, %cf7 : f32
      affine.store %v0, %m[%arg1] : memref<10xf32>
      %v2 = affine.load %m[%arg0] : memref<10xf32>
    }
  }

  // CHECK: memref.alloc() : memref<10xf32>
  // CHECK-NEXT: %[[cst:.*]] = arith.constant 7.000000e+00 : f32
  // CHECK-NEXT: %[[cst_0:.*]] = arith.constant 8.000000e+00 : f32
  // CHECK-NEXT: arith.addf %[[cst]], %[[cst_0]] : f32
  // CHECK-NEXT: arith.addf %[[cst]], %[[cst]] : f32
  // CHECK-NEXT: affine.for %{{.*}} = 0 to 10 {
  // CHECK-NEXT: affine.for
  // CHECK-NEXT:   affine.store
  // CHECK-NEXT:   affine.load

  return
}

// -----

func.func @load_after_load() {
  %m = memref.alloc() : memref<10xf32>
  %cf7 = arith.constant 7.0 : f32
  %cf8 = arith.constant 8.0 : f32

  affine.for %arg0 = 0 to 10 {
    %v0 = arith.addf %cf7, %cf8 : f32
    affine.for %arg1 = 0 to 10 {
      %v1 = arith.addf %cf7, %cf7 : f32
      %v3 = affine.load %m[%arg1] : memref<10xf32>
      %v2 = affine.load %m[%arg0] : memref<10xf32>
    }
  }

  // CHECK: memref.alloc() : memref<10xf32>
  // CHECK-NEXT: %[[cst:.*]] = arith.constant 7.000000e+00 : f32
  // CHECK-NEXT: %[[cst_0:.*]] = arith.constant 8.000000e+00 : f32
  // CHECK-NEXT: arith.addf %[[cst]], %[[cst_0]] : f32
  // CHECK-NEXT: arith.addf %[[cst]], %[[cst]] : f32
  // CHECK-NEXT: affine.for %{{.*}} = 0 to 10 {
  // CHECK-NEXT: affine.load
  // CHECK-NEXT: }
  // CHECK-NEXT: affine.for %{{.*}} = 0 to 10 {
  // CHECK-NEXT: %{{.*}} = affine.load %{{.*}}[%{{.*}}] : memref<10xf32>

  return
}

// -----

func.func @invariant_affine_if() {
  %m = memref.alloc() : memref<10xf32>
  %cf8 = arith.constant 8.0 : f32
  affine.for %arg0 = 0 to 10 {
    affine.for %arg1 = 0 to 10 {
      affine.if affine_set<(d0, d1) : (d1 - d0 >= 0)> (%arg0, %arg0) {
          %cf9 = arith.addf %cf8, %cf8 : f32
          affine.store %cf9, %m[%arg0] : memref<10xf32>

      }
    }
  }

  // CHECK: memref.alloc() : memref<10xf32>
  // CHECK-NEXT: %[[cst:.*]] = arith.constant 8.000000e+00 : f32
  // CHECK-NEXT: affine.for %{{.*}} = 0 to 10 {
  // CHECK-NEXT: }
  // CHECK-NEXT: %[[add:.*]] = arith.addf %[[cst]], %[[cst]] : f32
  // CHECK-NEXT: affine.for %{{.*}} = 0 to 10 {
  // CHECK-NEXT: affine.if
  // CHECK-NEXT: affine.store %[[add]]
  // CHECK-NEXT: }


  return
}

// -----

func.func @invariant_affine_if2() {
  %m = memref.alloc() : memref<10xf32>
  %cf8 = arith.constant 8.0 : f32
  affine.for %arg0 = 0 to 10 {
    affine.for %arg1 = 0 to 10 {
      affine.if affine_set<(d0, d1) : (d1 - d0 >= 0)> (%arg0, %arg0) {
          %cf9 = arith.addf %cf8, %cf8 : f32
          affine.store %cf9, %m[%arg1] : memref<10xf32>

      }
    }
  }

  // CHECK: memref.alloc() : memref<10xf32>
  // CHECK-NEXT: %[[cst:.*]] = arith.constant 8.000000e+00 : f32
  // CHECK-NEXT: %[[add:.*]] = arith.addf %[[cst]], %[[cst]] : f32
  // CHECK-NEXT: affine.for %{{.*}} = 0 to 10 {
  // CHECK-NEXT: affine.for %{{.*}} = 0 to 10 {
  // CHECK-NEXT: affine.if
  // CHECK-NEXT:   affine.store %[[add]]
  // CHECK-NEXT: }
  // CHECK-NEXT: }


  return
}

// -----

func.func @invariant_affine_nested_if() {
  %m = memref.alloc() : memref<10xf32>
  %cf8 = arith.constant 8.0 : f32
  affine.for %arg0 = 0 to 10 {
    affine.for %arg1 = 0 to 10 {
      affine.if affine_set<(d0, d1) : (d1 - d0 >= 0)> (%arg0, %arg0) {
          %cf9 = arith.addf %cf8, %cf8 : f32
          affine.store %cf9, %m[%arg0] : memref<10xf32>
          affine.if affine_set<(d0, d1) : (d1 - d0 >= 0)> (%arg0, %arg0) {
            affine.store %cf9, %m[%arg1] : memref<10xf32>
          }
      }
    }
  }

  // CHECK: memref.alloc() : memref<10xf32>
  // CHECK-NEXT: %[[cst:.*]] = arith.constant 8.000000e+00 : f32
  // CHECK-NEXT: %[[add:.*]] = arith.addf %[[cst]], %[[cst]] : f32
  // CHECK-NEXT: affine.for %[[arg0:.*]] = 0 to 10 {
  // CHECK-NEXT: affine.for %[[arg1:.*]] = 0 to 10 {
  // CHECK-NEXT: affine.if
  // CHECK-NEXT: affine.store %[[add]], %{{.*}}[%[[arg0]]] : memref<10xf32>
  // CHECK-NEXT: affine.if
  // CHECK-NEXT: affine.store %[[add]], %{{.*}}[%[[arg1]]] : memref<10xf32>
  // CHECK-NEXT: }
  // CHECK-NEXT: }
  // CHECK-NEXT: }


  return
}

// -----

func.func @invariant_affine_nested_if_else() {
  %m = memref.alloc() : memref<10xf32>
  %cf8 = arith.constant 8.0 : f32
  affine.for %arg0 = 0 to 10 {
    affine.for %arg1 = 0 to 10 {
      affine.if affine_set<(d0, d1) : (d1 - d0 >= 0)> (%arg0, %arg0) {
          %cf9 = arith.addf %cf8, %cf8 : f32
          affine.store %cf9, %m[%arg0] : memref<10xf32>
          affine.if affine_set<(d0, d1) : (d1 - d0 >= 0)> (%arg0, %arg0) {
            affine.store %cf9, %m[%arg0] : memref<10xf32>
          } else {
            affine.store %cf9, %m[%arg1] : memref<10xf32>
          }
      }
    }
  }

  // CHECK: memref.alloc() : memref<10xf32>
  // CHECK-NEXT: %[[cst:.*]] = arith.constant 8.000000e+00 : f32
  // CHECK-NEXT: %[[add:.*]] = arith.addf %[[cst]], %[[cst]] : f32
  // CHECK-NEXT: affine.for %[[arg0:.*]] = 0 to 10 {
  // CHECK-NEXT: affine.for %[[arg1:.*]] = 0 to 10 {
  // CHECK-NEXT: affine.if
  // CHECK-NEXT: affine.store %[[add]], %{{.*}}[%[[arg0]]] : memref<10xf32>
  // CHECK-NEXT: affine.if
  // CHECK-NEXT: affine.store %[[add]], %{{.*}}[%[[arg0]]] : memref<10xf32>
  // CHECK-NEXT: } else {
  // CHECK-NEXT: affine.store %[[add]], %{{.*}}[%[[arg1]]] : memref<10xf32>
  // CHECK-NEXT: }
  // CHECK-NEXT: }
  // CHECK-NEXT: }


  return
}

// -----

func.func @invariant_affine_nested_if_else2() {
  %m = memref.alloc() : memref<10xf32>
  %m2 = memref.alloc() : memref<10xf32>
  %cf8 = arith.constant 8.0 : f32
  affine.for %arg0 = 0 to 10 {
    affine.for %arg1 = 0 to 10 {
      affine.if affine_set<(d0, d1) : (d1 - d0 >= 0)> (%arg0, %arg0) {
          %cf9 = arith.addf %cf8, %cf8 : f32
          %tload1 = affine.load %m[%arg0] : memref<10xf32>
          affine.if affine_set<(d0, d1) : (d1 - d0 >= 0)> (%arg0, %arg0) {
            affine.store %cf9, %m2[%arg0] : memref<10xf32>
          } else {
            %tload2 = affine.load %m[%arg0] : memref<10xf32>
          }
      }
    }
  }

  // CHECK: memref.alloc() : memref<10xf32>
  // CHECK-NEXT: memref.alloc() : memref<10xf32>
  // CHECK-NEXT: %[[cst:.*]] = arith.constant 8.000000e+00 : f32
  // CHECK-NEXT: affine.for %[[arg0:.*]] = 0 to 10 {
  // CHECK-NEXT: }
  // CHECK-NEXT: %[[add:.*]] = arith.addf %[[cst]], %[[cst]] : f32
  // CHECK-NEXT: affine.for %{{.*}} = 0 to 10 {
  // CHECK-NEXT: affine.if
  // CHECK-NEXT: affine.load {{.*}}[%[[arg0]]] : memref<10xf32>
  // CHECK-NEXT: affine.if
  // CHECK-NEXT: affine.store %[[add]], %{{.*}}[%[[arg0]]] : memref<10xf32>
  // CHECK-NEXT: } else {
  // CHECK-NEXT: affine.load {{.*}}[%[[arg0]]] : memref<10xf32>
  // CHECK-NEXT: }
  // CHECK-NEXT: }


  return
}

// -----

func.func @invariant_affine_nested_if2() {
  %m = memref.alloc() : memref<10xf32>
  %cf8 = arith.constant 8.0 : f32
  affine.for %arg0 = 0 to 10 {
    affine.for %arg1 = 0 to 10 {
      affine.if affine_set<(d0, d1) : (d1 - d0 >= 0)> (%arg0, %arg0) {
          %cf9 = arith.addf %cf8, %cf8 : f32
          %v1 = affine.load %m[%arg0] : memref<10xf32>
          affine.if affine_set<(d0, d1) : (d1 - d0 >= 0)> (%arg0, %arg0) {
            %v2 = affine.load %m[%arg0] : memref<10xf32>
          }
      }
    }
  }

  // CHECK: memref.alloc() : memref<10xf32>
  // CHECK-NEXT: %[[cst:.*]] = arith.constant 8.000000e+00 : f32
  // CHECK-NEXT: affine.for %{{.*}} = 0 to 10 {
  // CHECK-NEXT: }
  // CHECK-NEXT: %[[add:.*]] = arith.addf %[[cst]], %[[cst]] : f32
  // CHECK-NEXT: affine.for %[[arg0:.*]] = 0 to 10 {
  // CHECK-NEXT: affine.if
  // CHECK-NEXT: affine.load {{.*}}[%[[arg0]]] : memref<10xf32>
  // CHECK-NEXT: affine.if
  // CHECK-NEXT: affine.load {{.*}}[%[[arg0]]] : memref<10xf32>
  // CHECK-NEXT: }
  // CHECK-NEXT: }


  return
}

// -----

func.func @invariant_affine_for_inside_affine_if() {
  %m = memref.alloc() : memref<10xf32>
  %cf8 = arith.constant 8.0 : f32
  affine.for %arg0 = 0 to 10 {
    affine.for %arg1 = 0 to 10 {
      affine.if affine_set<(d0, d1) : (d1 - d0 >= 0)> (%arg0, %arg0) {
          %cf9 = arith.addf %cf8, %cf8 : f32
          affine.store %cf9, %m[%arg0] : memref<10xf32>
          affine.for %arg2 = 0 to 10 {
            affine.store %cf9, %m[%arg2] : memref<10xf32>
          }
      }
    }
  }

  // CHECK: memref.alloc() : memref<10xf32>
  // CHECK-NEXT: %[[cst:.*]] = arith.constant 8.000000e+00 : f32
  // CHECK-NEXT: %[[add:.*]] = arith.addf %[[cst]], %[[cst]] : f32
  // CHECK-NEXT: affine.for %[[arg0:.*]] = 0 to 10 {
  // CHECK-NEXT: affine.for %[[arg1:.*]] = 0 to 10 {
  // CHECK-NEXT: affine.if
  // CHECK-NEXT: affine.store %[[add]], %{{.*}}[%[[arg0]]] : memref<10xf32>
  // CHECK-NEXT: affine.for %[[arg2:.*]] = 0 to 10 {
  // CHECK-NEXT: affine.store %[[add]], %{{.*}}[%[[arg2]]] : memref<10xf32>
  // CHECK-NEXT: }
  // CHECK-NEXT: }
  // CHECK-NEXT: }


  return
}

// -----

func.func @invariant_constant_and_load() {
  %m = memref.alloc() : memref<100xf32>
  %m2 = memref.alloc() : memref<100xf32>
  affine.for %arg0 = 0 to 5 {
    %c0 = arith.constant 0 : index
    %v = affine.load %m2[%c0] : memref<100xf32>
    affine.store %v, %m[%arg0] : memref<100xf32>
  }

  // CHECK: memref.alloc() : memref<100xf32>
  // CHECK-NEXT: memref.alloc() : memref<100xf32>
  // CHECK-NEXT: arith.constant 0 : index
  // CHECK-NEXT: affine.load
  // CHECK-NEXT: affine.for %{{.*}} = 0 to 5 {
  // CHECK-NEXT:  affine.store


  return
}

// -----

func.func @nested_load_store_same_memref() {
  %m = memref.alloc() : memref<10xf32>
  %cst = arith.constant 8.0 : f32
  %c0 = arith.constant 0 : index
   affine.for %arg0 = 0 to 10 {
    %v0 = affine.load %m[%c0] : memref<10xf32>
    affine.for %arg1 = 0 to 10 {
      affine.store %cst, %m[%arg1] : memref<10xf32>
    }
  }

  // CHECK: memref.alloc() : memref<10xf32>
  // CHECK-NEXT: %[[cst:.*]] = arith.constant 8.000000e+00 : f32
  // CHECK-NEXT: arith.constant 0 : index
  // CHECK-NEXT: affine.for %{{.*}} = 0 to 10 {
  // CHECK-NEXT:   affine.load
  // CHECK-NEXT:   affine.for
  // CHECK-NEXT:    affine.store %[[cst]]


  return
}

// -----

func.func @nested_load_store_same_memref2() {
  %m = memref.alloc() : memref<10xf32>
  %cst = arith.constant 8.0 : f32
  %c0 = arith.constant 0 : index
   affine.for %arg0 = 0 to 10 {
     affine.store %cst, %m[%c0] : memref<10xf32>
      affine.for %arg1 = 0 to 10 {
        %v0 = affine.load %m[%arg0] : memref<10xf32>
    }
  }

  // CHECK: memref.alloc() : memref<10xf32>
  // CHECK-NEXT: %[[cst:.*]] = arith.constant 8.000000e+00 : f32
  // CHECK-NEXT: arith.constant 0 : index
  // CHECK-NEXT: affine.for %{{.*}} = 0 to 10 {
  // CHECK-NEXT: }
  // CHECK-NEXT: affine.for %{{.*}} = 0 to 10 {
  // CHECK-NEXT:   affine.store %[[cst]]
  // CHECK-NEXT:   affine.load


  return
}

// -----

// CHECK-LABEL:   func @do_not_hoist_dependent_side_effect_free_op
func.func @do_not_hoist_dependent_side_effect_free_op(%arg0: memref<10x512xf32>) {
  %0 = memref.alloca() : memref<1xf32>
  %cst = arith.constant 8.0 : f32
  affine.for %i = 0 to 512 {
    affine.for %j = 0 to 10 {
      %5 = affine.load %arg0[%i, %j] : memref<10x512xf32>
      %6 = affine.load %0[0] : memref<1xf32>
      %add = arith.addf %5, %6 : f32
      affine.store %add, %0[0] : memref<1xf32>
    }
    %3 = affine.load %0[0] : memref<1xf32>
    %4 = arith.mulf %3, %cst : f32 // It shouldn't be hoisted.
  }
  return
}

// CHECK:       affine.for
// CHECK-NEXT:    affine.for
// CHECK-NEXT:      affine.load
// CHECK-NEXT:      affine.load
// CHECK-NEXT:      arith.addf
// CHECK-NEXT:      affine.store
// CHECK-NEXT:    }
// CHECK-NEXT:    affine.load
// CHECK-NEXT:    arith.mulf
// CHECK-NEXT:  }

// -----

// CHECK-LABEL: func @vector_loop_nothing_invariant
func.func @vector_loop_nothing_invariant() {
  %m1 = memref.alloc() : memref<40xf32>
  %m2 = memref.alloc() : memref<40xf32>
  affine.for %arg0 = 0 to 10 {
    %v0 = affine.vector_load %m1[%arg0*4] : memref<40xf32>, vector<4xf32>
    %v1 = affine.vector_load %m2[%arg0*4] : memref<40xf32>, vector<4xf32>
    %v2 = arith.addf %v0, %v1 : vector<4xf32>
    affine.vector_store %v2, %m1[%arg0*4] : memref<40xf32>, vector<4xf32>
  }
  return
}

// CHECK:       affine.for
// CHECK-NEXT:    affine.vector_load
// CHECK-NEXT:    affine.vector_load
// CHECK-NEXT:    arith.addf
// CHECK-NEXT:    affine.vector_store
// CHECK-NEXT:  }

// -----

// CHECK-LABEL: func @vector_loop_all_invariant
func.func @vector_loop_all_invariant() {
  %m1 = memref.alloc() : memref<4xf32>
  %m2 = memref.alloc() : memref<4xf32>
  %m3 = memref.alloc() : memref<4xf32>
  affine.for %arg0 = 0 to 10 {
    %v0 = affine.vector_load %m1[0] : memref<4xf32>, vector<4xf32>
    %v1 = affine.vector_load %m2[0] : memref<4xf32>, vector<4xf32>
    %v2 = arith.addf %v0, %v1 : vector<4xf32>
    affine.vector_store %v2, %m3[0] : memref<4xf32>, vector<4xf32>
  }
  return
}

// CHECK:       memref.alloc()
// CHECK-NEXT:  memref.alloc()
// CHECK-NEXT:  memref.alloc()
// CHECK-NEXT:  affine.vector_load
// CHECK-NEXT:  affine.vector_load
// CHECK-NEXT:  arith.addf
// CHECK-NEXT:  affine.vector_store
// CHECK-NEXT:  affine.for

// -----

#set = affine_set<(d0): (d0 - 10 >= 0)>
// CHECK-LABEL:   func @affine_if_not_invariant(
func.func @affine_if_not_invariant(%buffer: memref<1024xf32>) -> f32 {
  %sum_init_0 = arith.constant 0.0 : f32
  %sum_init_1 = arith.constant 1.0 : f32
  %res = affine.for %i = 0 to 10 step 2 iter_args(%sum_iter = %sum_init_0) -> f32 {
    %t = affine.load %buffer[%i] : memref<1024xf32>
    %sum_next = affine.if #set(%i) -> (f32) {
      %new_sum = arith.addf %sum_iter, %t : f32
      affine.yield %new_sum : f32
    } else {
      affine.yield %sum_iter : f32
    }
    %modified_sum = arith.addf %sum_next, %sum_init_1 : f32
    affine.yield %modified_sum : f32
  }
  return %res : f32
}

// CHECK:       arith.constant 0.000000e+00 : f32
// CHECK-NEXT:  arith.constant 1.000000e+00 : f32
// CHECK-NEXT:  affine.for
// CHECK-NEXT:  affine.load
// CHECK-NEXT:  affine.if
// CHECK-NEXT:  arith.addf
// CHECK-NEXT:  affine.yield
// CHECK-NEXT:  } else {
// CHECK-NEXT:  affine.yield
// CHECK-NEXT:  }
// CHECK-NEXT:  arith.addf
// CHECK-NEXT:  affine.yield
// CHECK-NEXT:  }

// -----

// CHECK-LABEL:   func @affine_for_not_invariant(
func.func @affine_for_not_invariant(%in : memref<30x512xf32, 1>,
                               %out : memref<30x1xf32, 1>) {
  %sum_0 = arith.constant 0.0 : f32
  %cst_0 = arith.constant 1.1 : f32
  affine.for %j = 0 to 30 {
    %sum = affine.for %i = 0 to 512 iter_args(%sum_iter = %sum_0) -> (f32) {
      %t = affine.load %in[%j,%i] : memref<30x512xf32,1>
      %sum_next = arith.addf %sum_iter, %t : f32
      affine.yield %sum_next : f32
    }
    %mod_sum = arith.mulf %sum, %cst_0 : f32
    affine.store %mod_sum, %out[%j, 0] : memref<30x1xf32, 1>
  }
  return
}

// CHECK:       arith.constant 0.000000e+00 : f32
// CHECK-NEXT:  arith.constant 1.100000e+00 : f32
// CHECK-NEXT:  affine.for
// CHECK-NEXT:  affine.for
// CHECK-NEXT:  affine.load
// CHECK-NEXT:  arith.addf
// CHECK-NEXT:  affine.yield
// CHECK-NEXT:  }
// CHECK-NEXT:  arith.mulf
// CHECK-NEXT:  affine.store

// -----

// CHECK-LABEL: func @use_of_iter_operands_invariant
func.func @use_of_iter_operands_invariant(%m : memref<10xindex>) {
  %sum_1 = arith.constant 0 : index
  %v0 = affine.for %arg1 = 0 to 11 iter_args (%prevAccum = %sum_1) -> index {
    %prod = arith.muli %sum_1, %sum_1 : index
    %newAccum = arith.addi %prevAccum, %prod : index
    affine.yield %newAccum : index
  }
  return
}

// CHECK:       constant
// CHECK-NEXT:  muli
// CHECK-NEXT:  affine.for
// CHECK-NEXT:    addi
// CHECK-NEXT:    affine.yield

// -----

// CHECK-LABEL: func @use_of_iter_args_not_invariant
func.func @use_of_iter_args_not_invariant(%m : memref<10xindex>) {
  %sum_1 = arith.constant 0 : index
  %v0 = affine.for %arg1 = 0 to 11 iter_args (%prevAccum = %sum_1) -> index {
    %newAccum = arith.addi %prevAccum, %sum_1 : index
    affine.yield %newAccum : index
  }
  return
}

// CHECK:       arith.constant
// CHECK-NEXT:  affine.for
// CHECK-NEXT:  arith.addi
// CHECK-NEXT:  affine.yield

#map = affine_map<(d0) -> (64, d0 * -64 + 1020)>
// CHECK-LABEL: func.func @affine_parallel
func.func @affine_parallel(%memref_8: memref<4090x2040xf32>, %x: index) {
  %cst = arith.constant 0.000000e+00 : f32
  affine.parallel (%arg3) = (0) to (32) {
    affine.for %arg4 = 0 to 16 {
      affine.parallel (%arg5, %arg6) = (0, 0) to (min(128, 122), min(64, %arg3 * -64 + 2040)) {
        affine.for %arg7 = 0 to min #map(%arg4) {
          affine.store %cst, %memref_8[%arg5 + 3968, %arg6 + %arg3 * 64] : memref<4090x2040xf32>
        }
      }
    }
  }
  // The store is inside a loop with an unknown (non-constant) trip count, so
  // it must not be hoisted: the loop might not execute at runtime.
  // CHECK:       affine.parallel
  // CHECK-NEXT:    affine.for
  // CHECK-NEXT:      affine.parallel
  // CHECK-NEXT:        affine.for
  // CHECK-NEXT:          affine.store

  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c32 = arith.constant 32 : index
  scf.parallel (%arg3) = (%c0) to (%c32) step (%c1) {
    affine.for %arg4 = 0 to 16 {
      affine.parallel (%arg5, %arg6) = (0, 0) to (min(128, 122), min(64, %x * -64 + 2040)) {
        affine.for %arg7 = 0 to min #map(%arg4) {
          affine.store %cst, %memref_8[%arg5 + 3968, %arg6] : memref<4090x2040xf32>
        }
      }
    }
  }
  // CHECK:       scf.parallel
  // CHECK-NEXT:    affine.for
  // CHECK-NEXT:      affine.parallel
  // CHECK-NEXT:        affine.for
  // CHECK-NEXT:          affine.store

  affine.for %arg3 = 0 to 32 {
    affine.for %arg4 = 0 to 16 {
      affine.parallel (%arg5, %arg6) = (0, 0) to (min(128, 122), min(64, %arg3 * -64 + 2040)) {
        // Unknown region-holding op for this pass.
        scf.for %arg7 = %c0 to %x step %c1 {
          affine.store %cst, %memref_8[%arg5 + 3968, %arg6 + %arg3 * 64] : memref<4090x2040xf32>
        }
      }
    }
  }
  // CHECK:       affine.for
  // CHECK-NEXT:    affine.for
  // CHECK-NEXT:      affine.parallel
  // CHECK-NEXT:        scf.for
  // CHECK-NEXT:          affine.store

  return
}

// -----

// CHECK-LABEL: func.func @affine_invariant_use_after_dma
#map = affine_map<(d0) -> (d0 * 163840)>
func.func @affine_invariant_use_after_dma(%arg0: memref<10485760xi32>, %arg1: memref<1xi32>, %arg2: memref<10485760xi32>) {
  %c320 = arith.constant 320 : index
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %alloc = memref.alloc() alignment = 16 : memref<0xi32, 2>
  %alloc_0 = memref.alloc() : memref<1xi32, 2>
  affine.for %arg3 = 0 to 64 {
    %0 = affine.apply #map(%arg3)
    %alloc_1 = memref.alloc() alignment = 16 : memref<0xi32, 2>
    %alloc_2 = memref.alloc() : memref<320xi32, 2>
    affine.dma_start %arg0[%0], %alloc_2[%c0], %alloc_1[%c0], %c320 : memref<10485760xi32>, memref<320xi32, 2>, memref<0xi32, 2>
    affine.dma_start %arg1[%c0], %alloc_0[%c0], %alloc[%c0], %c1 : memref<1xi32>, memref<1xi32, 2>, memref<0xi32, 2>
    affine.dma_wait %alloc_1[%c0], %c320 : memref<0xi32, 2>
    affine.dma_wait %alloc[%c0], %c1 : memref<0xi32, 2>
    %1 = affine.apply #map(%arg3)
    %alloc_3 = memref.alloc() alignment = 16 : memref<0xi32, 2>
    %alloc_4 = memref.alloc() : memref<320xi32, 2>
    affine.for %arg4 = 0 to 320 {
      %2 = affine.load %alloc_2[%arg4] : memref<320xi32, 2>
      %3 = affine.load %alloc_0[0] : memref<1xi32, 2>
      %4 = arith.addi %2, %3 : i32
      %5 = arith.addi %4, %2 : i32
      affine.store %5, %alloc_4[%arg4] : memref<320xi32, 2>
    }
    affine.dma_start %alloc_4[%c0], %arg2[%1], %alloc_3[%c0], %c320 : memref<320xi32, 2>, memref<10485760xi32>, memref<0xi32, 2>
    affine.dma_wait %alloc_3[%c0], %c320 : memref<0xi32, 2>
  }
  return
}
// CHECK: %[[zero:.*]] = arith.constant 0 : index
// CHECK: %[[scalar_mem:.*]] = memref.alloc() : memref<1xi32, 2>
// CHECK: affine.dma_start %arg1[%[[zero]]], %alloc_0[%[[zero]]], %alloc[%[[zero]]], %c1
// CHECK: affine.load %[[scalar_mem]][0]

// -----

// CHECK-LABEL: func @affine_prefetch_invariant
func.func @affine_prefetch_invariant() {
  %0 = memref.alloc() : memref<10x10xf32>
  affine.for %i0 = 0 to 10 {
    affine.for %i1 = 0 to 10 {
      %1 = affine.load %0[%i0, %i1] : memref<10x10xf32>
      // A prefetch shouldn't be hoisted.
      affine.prefetch %0[%i0, %i0], write, locality<0>, data : memref<10x10xf32>
    }
  }

  // CHECK:      memref.alloc() : memref<10x10xf32>
  // CHECK-NEXT: affine.for %{{.*}} = 0 to 10 {
  // CHECK-NEXT:   affine.for %{{.*}} = 0 to 10 {
  // CHECK-NEXT:     affine.load %{{.*}}[%{{.*}}  : memref<10x10xf32>
  // CHECK-NEXT:     affine.prefetch
  // CHECK-NEXT:   }
  // CHECK-NEXT: }
  return
}

// Side-effecting ops shouldn't be hoisted.

// CHECK-LABEL: func @side_effecting_ops
func.func @side_effecting_ops() {
  %cst = arith.constant 0.0 : f32
  %m0 = memref.alloc(): memref<1x512x16x16xf32>
  %0 = gpu.wait async
  affine.for %arg783 = 0 to 14 {
    affine.for %arg784 = 0 to 14 {
      affine.parallel (%arg785) = (0) to (512) {
        affine.for %arg786 = 0 to 1 {
          affine.for %arg787 = 0 to 1 {
            affine.for %arg788 = 0 to 1 {
              %m1 = memref.alloc() : memref<1xf32, 3>
              %m2 = memref.alloc() : memref<1xf32, 3>
              affine.store %cst, %m1[0] : memref<1xf32, 3>
              affine.store %cst, %m2[0] : memref<1xf32, 3>
              %memref_2897, %asyncToken_2898 = gpu.alloc async [%0] () : memref<1x512x16x16xf32>
              %2432 = gpu.memcpy async [%0] %memref_2897, %m0 : memref<1x512x16x16xf32>, memref<1x512x16x16xf32>
              affine.for %arg789 = 0 to 16 {
                affine.for %arg790 = 0 to 16 {
                  affine.store %cst, %memref_2897[0, %arg785 + %arg788, %arg789, %arg790] : memref<1x512x16x16xf32>
                }
              }
              memref.dealloc %m2 : memref<1xf32, 3>
              memref.dealloc %m1 : memref<1xf32, 3>
              %2433 = gpu.memcpy async [%0] %m0, %memref_2897 : memref<1x512x16x16xf32>, memref<1x512x16x16xf32>
              %2434 = gpu.dealloc async [%asyncToken_2898] %memref_2897 : memref<1x512x16x16xf32>
            }
          }
        }
      }
    }
  }
  // CHECK:      affine.for %{{.*}} = 0 to 1
  // CHECK-NEXT:   affine.for %{{.*}} = 0 to 1
  // CHECK:          memref.alloc
  // CHECK:          memref.alloc
  // CHECK:          gpu.memcpy
  // CHECK:          affine.for %{{.*}} = 0 to 16
  // CHECK:            affine.for %{{.*}} = 0 to 16
  // CHECK:          memref.dealloc
  return
}

// -----

// Pure (side-effect-free) ops may still be hoisted from zero-trip-count loops
// since they have no observable effect. The side-effectful op that uses the
// hoisted result must remain in the loop.

// CHECK-LABEL: func @hoist_pure_from_zero_trip_count_loop
func.func @hoist_pure_from_zero_trip_count_loop(%x: i32, %y: i32) -> i32 {
  // CHECK:      %[[Z:.*]] = arith.addi %arg0, %arg1
  // CHECK:      affine.for {{.*}} = 0 to 0 {
  // CHECK-NEXT:   affine.store %[[Z]]
  // CHECK-NEXT: }
  %alloc = memref.alloc() : memref<1xi32>
  affine.for %i = 0 to 0 {
    // arith.addi is pure and loop-invariant — it should be hoisted even though
    // the loop never executes.
    %z = arith.addi %x, %y : i32
    // The store is not pure so it must stay in the loop.
    affine.store %z, %alloc[0] : memref<1xi32>
  }
  %r = affine.load %alloc[0] : memref<1xi32>
  return %r : i32
}

// -----

// Side-effectful ops must not be hoisted from zero-trip-count loops, because
// those loops never execute and hoisting would change observable behavior.

// CHECK-LABEL: func @no_hoist_from_zero_trip_count_loop
func.func @no_hoist_from_zero_trip_count_loop(%x: i32) -> i32 {
  %alloc = memref.alloc() : memref<1xi32>
  %c42 = arith.constant 42 : i32
  affine.store %c42, %alloc[0] : memref<1xi32>
  affine.for %i = 0 to 0 {
    // This store must not be hoisted: the loop body is never executed.
    affine.store %x, %alloc[0] : memref<1xi32>
  }
  // CHECK:      affine.store %c42{{.*}}, %alloc[0]
  // CHECK:      affine.for {{.*}} = 0 to 0 {
  // CHECK-NEXT:   affine.store %arg0, %alloc[0]
  // CHECK-NEXT: }
  %r = affine.load %alloc[0] : memref<1xi32>
  return %r : i32
}

// -----

// The bounds are not constant, but the upper bound is below the lower bound, so
// this loop never executes either.

// CHECK-LABEL: func @no_hoist_from_zero_trip_count_loop_nonconstant_bounds
// CHECK-SAME:    (%[[X:.*]]: i32,
func.func @no_hoist_from_zero_trip_count_loop_nonconstant_bounds(%x: i32, %n: index) -> i32 {
  %alloc = memref.alloc() : memref<1xi32>
  %c42 = arith.constant 42 : i32
  affine.store %c42, %alloc[0] : memref<1xi32>
  affine.for %i = affine_map<(d0) -> (d0)>(%n) to affine_map<(d0) -> (d0 - 2)>(%n) {
    affine.store %x, %alloc[0] : memref<1xi32>
  }
  // CHECK:      %[[ALLOC:.*]] = memref.alloc()
  // CHECK:      %[[C42:.*]] = arith.constant 42 : i32
  // CHECK:      affine.store %[[C42]], %[[ALLOC]][0]
  // CHECK:      affine.for
  // CHECK-NEXT:   affine.store %[[X]], %[[ALLOC]][0]
  // CHECK-NEXT: }
  %r = affine.load %alloc[0] : memref<1xi32>
  return %r : i32
}

// -----

// Side-effectful ops must not be hoisted from loops with an unknown (dynamic)
// trip count, because such a loop may not execute at all (e.g. when the upper
// bound is zero at runtime). Only pure ops may be hoisted.

// CHECK-LABEL: func @unknown_trip_count_store_not_hoisted
func.func @unknown_trip_count_store_not_hoisted(%x: i32, %n: index) -> i32 {
  %alloc = memref.alloc() : memref<1xi32>
  %c42 = arith.constant 42 : i32
  affine.store %c42, %alloc[0] : memref<1xi32>
  affine.for %i = 0 to %n {
    // This store must not be hoisted: if %n == 0 at runtime the loop body
    // never executes, and hoisting would change the observable result.
    affine.store %x, %alloc[0] : memref<1xi32>
  }
  // CHECK:      affine.store %c42{{.*}}, %alloc[0]
  // CHECK:      affine.for {{.*}} = 0 to %{{.*}} {
  // CHECK-NEXT:   affine.store %arg0, %alloc[0]
  // CHECK-NEXT: }
  %r = affine.load %alloc[0] : memref<1xi32>
  return %r : i32
}

// -----

// Pure loop-invariant ops are hoisted out of an affine.if that itself stays in
// the loop.

#set = affine_set<(d0) : (d0 - 4 >= 0)>

// CHECK-LABEL: func @hoist_invariant_op_from_affine_if
func.func @hoist_invariant_op_from_affine_if(%arg0: i32, %arg1: i32, %m: memref<16xi32>) {
  // CHECK: %[[MUL:.*]] = arith.muli %arg0, %arg1
  // CHECK: affine.for
  // CHECK:   affine.if
  // CHECK:     affine.store %[[MUL]]
  affine.for %i = 0 to 16 {
    affine.if #set(%i) {
      %0 = arith.muli %arg0, %arg1 : i32
      affine.store %0, %m[%i] : memref<16xi32>
    }
  }
  return
}

// -----

// Chains of invariant ops are hoisted from nested affine.if ops and else
// regions, while ops depending on the loop IV stay in place.

#set = affine_set<(d0) : (d0 - 4 >= 0)>

// CHECK-LABEL: func @hoist_invariant_chain_from_nested_affine_if
func.func @hoist_invariant_chain_from_nested_affine_if(%arg0: i32, %arg1: i32, %m: memref<16xi32>) {
  // CHECK: %[[MUL:.*]] = arith.muli %arg0, %arg1
  // CHECK: %[[ADD:.*]] = arith.addi %[[MUL]], %arg0
  // CHECK: %[[SUB:.*]] = arith.subi %[[ADD]], %arg1
  // CHECK: %[[XOR:.*]] = arith.xori %arg0, %arg1
  // CHECK: affine.for %[[IV:.*]] = 0 to 16
  // CHECK:   affine.store %[[SUB]]
  // CHECK:   %[[CAST:.*]] = arith.index_cast %[[IV]]
  // CHECK:   %[[VAR:.*]] = arith.addi %[[ADD]], %[[CAST]]
  // CHECK:   affine.store %[[VAR]]
  // CHECK:   affine.store %[[XOR]]
  affine.for %i = 0 to 16 {
    affine.if #set(%i) {
      %0 = arith.muli %arg0, %arg1 : i32
      %1 = arith.addi %0, %arg0 : i32
      affine.if #set(%i) {
        %2 = arith.subi %1, %arg1 : i32
        affine.store %2, %m[%i] : memref<16xi32>
      }
      %3 = arith.index_cast %i : index to i32
      %4 = arith.addi %1, %3 : i32
      affine.store %4, %m[%i] : memref<16xi32>
    } else {
      %5 = arith.xori %arg0, %arg1 : i32
      affine.store %5, %m[%i] : memref<16xi32>
    }
  }
  return
}

// -----

// Non-speculatable ops must not be hoisted out of an affine.if, since the
// condition may guard against undefined behavior (e.g. division by zero).

#set = affine_set<(d0) : (d0 - 4 >= 0)>

// CHECK-LABEL: func @no_hoist_non_speculatable_op_from_affine_if
func.func @no_hoist_non_speculatable_op_from_affine_if(%arg0: i32, %arg1: i32, %m: memref<16xi32>) {
  // CHECK: affine.for
  // CHECK:   affine.if
  // CHECK:     arith.divsi
  affine.for %i = 0 to 16 {
    affine.if #set(%i) {
      %0 = arith.divsi %arg0, %arg1 : i32
      affine.store %0, %m[%i] : memref<16xi32>
    }
  }
  return
}

// -----

func.func private @bump(memref<1xi32>)

// The call may write %A, so the load must stay inside the loop.
// CHECK-LABEL: func @load_not_hoisted_past_unknown_effect_call
func.func @load_not_hoisted_past_unknown_effect_call(%A: memref<1xi32>, %out: memref<4xi32>) {
  affine.for %i = 0 to 4 {
    func.call @bump(%A) : (memref<1xi32>) -> ()
    %v = affine.load %A[0] : memref<1xi32>
    affine.store %v, %out[%i] : memref<4xi32>
  }
  return
}
// CHECK:      affine.for
// CHECK-NEXT:   func.call @bump
// CHECK-NEXT:   affine.load
// CHECK-NEXT:   affine.store

// -----

func.func private @use(memref<1xi32>)

// The call may read %A, so the store must stay inside the loop.
// CHECK-LABEL: func @store_not_hoisted_past_unknown_effect_call
func.func @store_not_hoisted_past_unknown_effect_call(%A: memref<1xi32>, %c: i32) {
  affine.for %i = 0 to 4 {
    affine.store %c, %A[0] : memref<1xi32>
    func.call @use(%A) : (memref<1xi32>) -> ()
  }
  return
}
// CHECK:      affine.for
// CHECK-NEXT:   affine.store
// CHECK-NEXT:   func.call @use

// -----

// The yields of a hoisted value stay in place.

#set = affine_set<(d0) : (d0 - 4 >= 0)>

// CHECK-LABEL: func @hoist_yielded_invariant_op_from_affine_if
func.func @hoist_yielded_invariant_op_from_affine_if(%arg0: i32, %arg1: i32, %arg2: memref<16xi32>) -> i32 {
  // CHECK: %[[INIT:.*]] = arith.muli %arg0, %arg1
  // CHECK: %[[MUL:.*]] = arith.muli %arg0, %[[INIT]]
  // CHECK: affine.for
  // CHECK:   affine.if
  // CHECK:     affine.yield %[[MUL]]
  %0 = arith.muli %arg0, %arg1 : i32
  %res = affine.for %i = 0 to 16 iter_args(%acc = %0) -> (i32) {
    %next = affine.if #set(%i) -> i32 {
      %1 = arith.muli %arg0, %0 : i32
      affine.store %1, %arg2[%i] : memref<16xi32>
      affine.yield %1 : i32
    } else {
      affine.yield %acc : i32
    }
    affine.yield %next : i32
  }
  return %res : i32
}

// -----

// Pure loop-invariant ops are hoisted out of any control-flow region nested in
// the loop, not only out of affine.if.

// CHECK-LABEL: func @hoist_invariant_op_from_scf_if
func.func @hoist_invariant_op_from_scf_if(%arg0: i32, %arg1: i32, %m: memref<16xi32>) {
  // CHECK: %[[MUL:.*]] = arith.muli %arg0, %arg1
  // CHECK: affine.for
  // CHECK:   scf.if
  // CHECK:     affine.store %[[MUL]]
  affine.for %i = 0 to 16 {
    %t = arith.index_cast %i : index to i32
    %c = arith.cmpi sgt, %t, %arg0 : i32
    scf.if %c {
      %0 = arith.muli %arg0, %arg1 : i32
      affine.store %0, %m[%i] : memref<16xi32>
    }
  }
  return
}

// -----

// A non-speculatable memory-effect-free op must not be hoisted across a
// preceding op that may terminate execution.

// CHECK-LABEL: func @no_hoist_divsi_past_assert
func.func @no_hoist_divsi_past_assert(%arg0: i32, %arg1: i32, %m: memref<4xi32>) {
  %c0 = arith.constant 0 : i32
  %valid = arith.cmpi ne, %arg1, %c0 : i32
  affine.for %i = 0 to 4 {
    cf.assert %valid, "denominator must be nonzero"
    %q = arith.divsi %arg0, %arg1 : i32
    affine.store %q, %m[%i] : memref<4xi32>
  }
  return
}
// CHECK: affine.for
// CHECK-NEXT: cf.assert
// CHECK-NEXT: arith.divsi
// CHECK-NEXT: affine.store

// -----

// The same holds when the preceding op is a potentially non-returning call.

func.func private @exit(i32)

// CHECK-LABEL: func @no_hoist_divsi_past_call
func.func @no_hoist_divsi_past_call(%arg0: i32, %arg1: i32, %m: memref<4xi32>) {
  affine.for %i = 0 to 4 {
    func.call @exit(%arg0) : (i32) -> ()
    %q = arith.divsi %arg0, %arg1 : i32
    affine.store %q, %m[%i] : memref<4xi32>
  }
  return
}
// CHECK: affine.for
// CHECK-NEXT: func.call @exit
// CHECK-NEXT: arith.divsi
// CHECK-NEXT: affine.store

// -----

// Other division/remainder ops with an unknown operand are likewise unsafe to
// hoist.

// CHECK-LABEL: func @no_hoist_remui_past_assert
func.func @no_hoist_remui_past_assert(%arg0: i32, %arg1: i32, %m: memref<4xi32>) {
  %c0 = arith.constant 0 : i32
  %valid = arith.cmpi ne, %arg1, %c0 : i32
  affine.for %i = 0 to 4 {
    cf.assert %valid, "denominator must be nonzero"
    %q = arith.remui %arg0, %arg1 : i32
    affine.store %q, %m[%i] : memref<4xi32>
  }
  return
}
// CHECK: affine.for
// CHECK-NEXT: cf.assert
// CHECK-NEXT: arith.remui
// CHECK-NEXT: affine.store

// -----

// A division with a provably non-zero divisor is speculatable and is still
// hoisted.

// CHECK-LABEL: func @hoist_divsi_known_nonzero_divisor
func.func @hoist_divsi_known_nonzero_divisor(%arg0: i32, %m: memref<4xi32>) {
  %denom = arith.constant 2 : i32
  affine.for %i = 0 to 4 {
    %q = arith.divsi %arg0, %denom : i32
    affine.store %q, %m[%i] : memref<4xi32>
  }
  return
}
// CHECK: %[[DENOM:.*]] = arith.constant 2 : i32
// CHECK: %[[DIV:.*]] = arith.divsi %arg0, %[[DENOM]] : i32
// CHECK: affine.for
// CHECK: affine.store %[[DIV]]

// -----

// A non-speculatable op nested in a loop-invariant affine.if must not be
// hoisted out of the loop together with the if.

// CHECK-LABEL: func @no_hoist_divsi_nested_in_affine_if
func.func @no_hoist_divsi_nested_in_affine_if(%arg0: i32, %arg1: i32, %arg2: index, %m: memref<4xi32>) {
  %c0 = arith.constant 0 : i32
  %valid = arith.cmpi ne, %arg1, %c0 : i32
  affine.for %i = 0 to 4 {
    cf.assert %valid, "denominator must be nonzero"
    affine.if affine_set<()[s0] : (s0 - 1 >= 0)>()[%arg2] {
      %q = arith.divsi %arg0, %arg1 : i32
      affine.store %q, %m[0] : memref<4xi32>
    }
  }
  return
}
// CHECK: affine.for
// CHECK: cf.assert
// CHECK: affine.if
// CHECK: arith.divsi
// CHECK: affine.store

// -----

// Same, but with the non-speculatable op nested in an inner affine.for.

// CHECK-LABEL: func @no_hoist_divsi_nested_in_affine_for
func.func @no_hoist_divsi_nested_in_affine_for(%arg0: i32, %arg1: i32, %m: memref<4xi32>) {
  %c0 = arith.constant 0 : i32
  %valid = arith.cmpi ne, %arg1, %c0 : i32
  affine.for %i = 0 to 4 {
    cf.assert %valid, "denominator must be nonzero"
    affine.for %j = 0 to 4 {
      %q = arith.divsi %arg0, %arg1 : i32
      affine.store %q, %m[0] : memref<4xi32>
    }
  }
  return
}
// CHECK: affine.for
// CHECK: cf.assert
// CHECK: affine.for
// CHECK: arith.divsi
// CHECK: affine.store

// -----

// An operation cannot be hoisted if one of its regions captures a
// loop-dependent value. Hoisting the operation would move the region outside
// the scope of the captured value.

// CHECK-LABEL: func @region_capturing_loop_variant_value_not_hoisted
func.func @region_capturing_loop_variant_value_not_hoisted(%m: memref<4xi64>, %init: i64, %outside: i64) -> i64 {
  %c0 = arith.constant 0 : i32
  %c4 = arith.constant 4 : i32
  %c1 = arith.constant 1 : i32
  %one = arith.constant 1 : i64
  // CHECK: affine.for
  %r = affine.for %i = 0 to 4 iter_args(%acc = %init) -> (i64) {
    // CHECK-NEXT: affine.load
    %v = affine.load %m[%i] : memref<4xi64>
    // CHECK-NEXT: scf.for
    %s = scf.for %j = %c0 to %c4 step %c1 iter_args(%a = %outside) -> (i64) : i32 {
      %o = arith.ori %v, %one : i64
      %n = arith.addi %a, %o : i64
      scf.yield %n : i64
    }
    %acc2 = arith.addi %acc, %s : i64
    affine.yield %acc2 : i64
  }
  return %r : i64
}

// -----

// CHECK-LABEL: func @region_capturing_invariant_value_is_hoisted
func.func @region_capturing_invariant_value_is_hoisted(%init: i64, %outside: i64) -> i64 {
  %c0 = arith.constant 0 : i32
  %c4 = arith.constant 4 : i32
  %c1 = arith.constant 1 : i32
  %one = arith.constant 1 : i64
  // CHECK: scf.for
  // CHECK: affine.for
  %r = affine.for %i = 0 to 4 iter_args(%acc = %init) -> (i64) {
    %s = scf.for %j = %c0 to %c4 step %c1 iter_args(%a = %outside) -> (i64) : i32 {
      %o = arith.ori %outside, %one : i64
      %n = arith.addi %a, %o : i64
      scf.yield %n : i64
    }
    %acc2 = arith.addi %acc, %s : i64
    affine.yield %acc2 : i64
  }
  return %r : i64
}
