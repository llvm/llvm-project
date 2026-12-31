// RUN: mlir-opt -split-input-file -verify-diagnostics %s

// -----

%c0 = arith.constant 0 : index
%c1 = arith.constant 1 : index
%c4 = arith.constant 4 : index
scf.parallel (%iv) = (%c0) to (%c4) step (%c1) {
  scf.reduce
// expected-error@+1 {{expected one of ::mlir::gpu::Processor enum names}}
} {acc.par_dims = #acc<par_dims[thread_x, bad_dim]>}

// -----

%c0_2 = arith.constant 0 : index
%c1_2 = arith.constant 1 : index
%c4_2 = arith.constant 4 : index
scf.parallel (%iv) = (%c0_2) to (%c4_2) step (%c1_2) {
  scf.reduce
// expected-error@+1 {{expected one of ::mlir::gpu::Processor enum names}}
} {acc.par_dims = #acc<par_dims[gang]>}

// -----

%c32 = arith.constant 32 : index
// expected-error@+1 {{'acc.compute_region' op launch arguments must be results of acc.par_width operations}}
acc.compute_region launch(%arg0 = %c32) {
  acc.yield
} <{origin = "acc.parallel"}>

// -----

func.func @compute_region_inherent_attr_in_attr_dict() {
  // expected-error@+1 {{inherent attribute 'origin' cannot be parsed from attr-dict when strict properties in assembly format is enabled}}
  acc.compute_region {} <{origin = "acc.parallel"}> {origin = "acc.parallel"}
  return
}

// -----

// Use generic form to introduce an extra block argument.
%c64 = arith.constant 64 : index
%w = acc.par_width %c64 par_dim(#acc.par_dim<thread_x>)
// expected-error@+1 {{'acc.compute_region' op expected 1 block arguments (launch + input), got 2}}
"acc.compute_region"(%w) <{operandSegmentSizes = array<i32: 1, 0, 0>, origin = "acc.parallel"}> ({
^bb0(%arg0: index, %extra: index):
  "acc.yield"() : () -> ()
}) : (index) -> ()

// -----

func.func @compute_region_nested() {
  acc.compute_region {
    // expected-error@+1 {{'acc.compute_region' op cannot be nested inside another acc.compute_region}}
    acc.compute_region {
      acc.yield
    } <{origin = "acc.parallel"}>
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// -----

func.func @reduction_accumulate_invalid_operator() {
  %partial = arith.constant 1.0 : f32
  %private = memref.alloca() : memref<f32>
  acc.reduction_accumulate %partial to %private <addi>
      par_dims(#acc<par_dims[thread_x]>) : f32 -> memref<f32>
  // expected-error@-2 {{expected ::mlir::acc::ReductionOperator to be one of}}
  // expected-error@-3 {{failed to parse OpenACC_ReductionOperatorAttr}}
  return
}

// -----

func.func @reduction_accumulate_type_mismatch() {
  %wrong_ty = arith.constant 3.0 : f32
  %private_i32 = memref.alloca() : memref<i32>
  // expected-error@+1 {{pointer-like element type must match value type}}
  acc.reduction_accumulate %wrong_ty to %private_i32 <add>
      par_dims(#acc<par_dims[thread_x]>) : f32 -> memref<i32>
  return
}

// -----

func.func @reduction_accumulate_empty_par_dims() {
  %partial3 = arith.constant 4 : i32
  %private4 = memref.alloca() : memref<i32>
  // expected-error@+1 {{par_dims must specify at least one parallel dimension}}
  acc.reduction_accumulate %partial3 to %private4 <add>
      par_dims(#acc<par_dims[]>) : i32 -> memref<i32>
  return
}

// -----

func.func @reduction_accumulate_array_invalid_operator(%private: memref<4xi32>, %bounds: !acc.data_bounds_ty) {
  acc.reduction_accumulate_array %private bounds(%bounds) <addi>
      par_dims(#acc<par_dims[thread_x]>) : memref<4xi32>
  // expected-error@-2 {{expected ::mlir::acc::ReductionOperator to be one of}}
  // expected-error@-3 {{failed to parse OpenACC_ReductionOperatorAttr}}
  return
}

// -----

func.func @reduction_accumulate_array_empty_par_dims(%private: memref<4xi32>, %bounds: !acc.data_bounds_ty) {
  // expected-error@+1 {{par_dims must specify at least one parallel dimension}}
  acc.reduction_accumulate_array %private bounds(%bounds) <add>
      par_dims(#acc<par_dims[]>) : memref<4xi32>
  return
}

// -----

func.func @predicate_region_with_args() {
  acc.compute_region {
    // expected-error@+1 {{region cannot have any arguments}}
    acc.predicate_region {
    ^bb0(%arg0: index):
      %c0 = arith.constant 0 : index
    }
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// -----

func.func @predicate_region_outside_compute_region() {
  // expected-error@+1 {{must be nested within an acc.compute_region operation}}
  acc.predicate_region {
    %c0 = arith.constant 0 : i32
  }
  return
}

// -----

func.func @predicate_region_yield_count_mismatch() {
  acc.compute_region {
    // expected-error@+1 {{yielded operand count (0) must match result count (1)}}
    %0 = acc.predicate_region -> (i32) {
      %c0 = arith.constant 0 : i32
      acc.yield
    }
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// -----

func.func @predicate_region_yield_type_mismatch() {
  acc.compute_region {
    // expected-error@+1 {{yielded operand #0 type ('f32') must match result type ('i32')}}
    %0 = acc.predicate_region -> (i32) {
      %cst = arith.constant 1.0 : f32
      acc.yield %cst : f32
    }
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// -----

func.func @predicate_region_yield_defined_outside() {
  acc.compute_region {
    %c0 = arith.constant 0 : i32
    // expected-error@+1 {{yielded operand #0 must be defined within the predicate region}}
    %0 = acc.predicate_region -> (i32) {
      acc.yield %c0 : i32
    }
    acc.yield
  } <{origin = "acc.parallel"}>
  return
}

// -----

func.func @gpu_shared_memory_mismatched_runtime_attrs() {
  // expected-error@+1 {{dynamic_shared_memory_scaling_bytes and dynamic_shared_memory_fixed_bytes must both be present or both be absent}}
  %sm = acc.gpu_shared_memory()
      <{num_copies = 1 : i64,
       static_upper_bound_bytes = 512 : i64,
       dynamic_shared_memory_scaling_bytes = 4 : i64}>
      : () -> memref<8xf32, #gpu.address_space<workgroup>>
  return
}

// -----

func.func @gpu_shared_memory_non_workgroup_memref() {
  // expected-error@+1 {{result memref must use #gpu.address_space<workgroup>}}
  %sm = acc.gpu_shared_memory()
      <{num_copies = 1 : i64, static_upper_bound_bytes = 512 : i64}>
      : () -> memref<8xf32>
  return
}

// -----

func.func @gpu_shared_memory_zero_num_copies() {
  // expected-error@+1 {{num_copies must be positive}}
  %sm = acc.gpu_shared_memory()
      <{num_copies = 0 : i64, static_upper_bound_bytes = 512 : i64}>
      : () -> memref<8xf32, #gpu.address_space<workgroup>>
  return
}

// -----

func.func @gpu_shared_memory_negative_scaling_bytes() {
  // expected-error@+1 {{dynamic_shared_memory_scaling_bytes must be non-negative}}
  %sm = acc.gpu_shared_memory()
      <{num_copies = 1 : i64,
       static_upper_bound_bytes = 512 : i64,
       dynamic_shared_memory_scaling_bytes = -1 : i64,
       dynamic_shared_memory_fixed_bytes = 24 : i64}>
      : () -> memref<8xf32, #gpu.address_space<workgroup>>
  return
}

// -----

func.func @gpu_shared_memory_negative_fixed_bytes() {
  // expected-error@+1 {{dynamic_shared_memory_fixed_bytes must be non-negative}}
  %sm = acc.gpu_shared_memory()
      <{num_copies = 1 : i64,
       static_upper_bound_bytes = 512 : i64,
       dynamic_shared_memory_scaling_bytes = 12 : i64,
       dynamic_shared_memory_fixed_bytes = -1 : i64}>
      : () -> memref<8xf32, #gpu.address_space<workgroup>>
  return
}

// -----

func.func @nested_kernel_environment() {
  acc.kernel_environment {
    // expected-error@+1 {{must not be nested within another acc.kernel_environment}}
    acc.kernel_environment {
    }
  }
  return
}

// -----

func.func @reduction_destroy_yield_value(%arg0: memref<i32>) {
  // expected-error@+1 {{'acc.reduction_destroy' op region must be terminated by acc.yield with no operands}}
  acc.reduction_destroy %arg0 : memref<i32> {
    acc.yield %arg0 : memref<i32>
  }
  return
}

// -----

func.func @reduction_destroy_empty_region(%arg0: memref<i32>) {
  // expected-error@+1 {{'acc.reduction_destroy' op region #0 ('region') failed to verify constraint: region with 1 blocks}}
  "acc.reduction_destroy"(%arg0) ({}) : (memref<i32>) -> ()
  return
}

// -----

func.func @mapped_value_outside_kernel_environment(%d: !llvm.ptr) {
  %present = acc.present varPtr(%d : !llvm.ptr) varType(i64) -> !llvm.ptr
  // expected-error@+1 {{must be nested within an acc.kernel_environment}}
  %buffer = acc.mapped_value %present : !llvm.ptr
  return
}

// -----

func.func @mapped_value_inside_kernel_environment(%d: !llvm.ptr) {
  acc.kernel_environment {
    %present = acc.present varPtr(%d : !llvm.ptr) varType(i64) -> !llvm.ptr
    // expected-error@+1 {{var must be defined outside the enclosing acc.kernel_environment}}
    %buffer = acc.mapped_value %present : !llvm.ptr
  }
  return
}

// -----

func.func @mapped_value_not_a_data_entry(%d: !llvm.ptr) {
  acc.kernel_environment {
    // expected-error@+1 {{var must be defined by a data entry operation}}
    %buffer = acc.mapped_value %d : !llvm.ptr
  }
  return
}

// -----

func.func @mapped_value_of_deviceptr(%d: !llvm.ptr) {
  %dev = acc.deviceptr varPtr(%d : !llvm.ptr) varType(i64) -> !llvm.ptr
  acc.kernel_environment dataOperands(%dev : !llvm.ptr) {
    // expected-error@+1 {{var must not be a deviceptr operand}}
    %buffer = acc.mapped_value %dev : !llvm.ptr
  }
  return
}

// -----

func.func @mapped_value_lookup_only_of_data_operand(%d: !llvm.ptr, %cond: i1) {
  %present = acc.present varPtr(%d : !llvm.ptr) varType(i64) -> !llvm.ptr
  acc.kernel_environment dataOperands(%present : !llvm.ptr) {
    // expected-error@+1 {{lookup_only requires a var that is not a data operand of the enclosing acc.kernel_environment}}
    %buffer = acc.mapped_value %present lookup_only(%cond) : !llvm.ptr
  }
  return
}

// -----

func.func @mapped_value_lookup_only_inside_kernel_environment(%d: !llvm.ptr) {
  %copy = acc.copyin varPtr(%d : !llvm.ptr) varType(i64) -> !llvm.ptr
  acc.data dataOperands(%copy : !llvm.ptr) {
    acc.kernel_environment {
      %true = arith.constant true
      // expected-error@+1 {{lookup_only must be defined outside the enclosing acc.kernel_environment}}
      %buffer = acc.mapped_value %copy lookup_only(%true) : !llvm.ptr
    }
    acc.terminator
  }
  return
}
