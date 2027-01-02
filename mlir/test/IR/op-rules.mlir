// RUN: mlir-opt %s -split-input-file -verify-diagnostics | FileCheck %s

// CHECK-LABEL: func @valid
func.func @valid(%v: vector<4xf32>, %i: i32, %x: index) {
  // CHECK: test.rules_attr first
  test.rules_attr first %i <{fast}> : i32
  // CHECK: test.rules_attr second
  test.rules_attr second %v <{dims = [1, 2], width = 16 : i32, params = #test.attr_params<2, 7>}> : vector<4xf32>
  // CHECK: test.rules_operands first
  test.rules_operands first [] []
  // CHECK: test.rules_operands second
  test.rules_operands second [%x, %x] [%x, %x]
  // CHECK: test.rules_loop
  %0 = test.rules_loop {
    "test.return"(%i) : (i32) -> ()
  } : i32
  // Deferred rules are not checked by the verifier.
  // CHECK: test.rules_alloc_shared
  test.rules_alloc_shared <{alignment = 64 : i64, size = 1048576 : i64}>
  return
}

// -----

func.func @exclusion(%i: i32) {
  // expected-error @below {{'test.rules_attr' op 'exact' must not be set when 'fast' is set}}
  test.rules_attr first %i <{exact, fast}> : i32
  return
}

// -----

func.func @type(%v: vector<4xi32>) {
  // expected-error @below {{the type of 'input' must be 32-bit float or vector of 32-bit float values when 'kind' is second or third, but got 'input' of type 'vector<4xi32>'}}
  test.rules_attr second %v : vector<4xi32>
  return
}

// -----

func.func @optional_int(%i: i32) {
  // expected-error @below {{'width' must be 8, 16, or 32 when 'width' is present}}
  test.rules_attr first %i <{width = 12 : i32}> : i32
  return
}

// -----

func.func @array_size(%i: i32) {
  // expected-error @below {{the size of 'dims' must be 2 when 'dims' is present, but got 'dims' with 1 elements}}
  test.rules_attr first %i <{dims = [1]}> : i32
  return
}

// -----

func.func @attr_param(%i: i32) {
  // expected-error @below {{'params.v0' must be 1 or 2 when 'params' is present}}
  test.rules_attr first %i <{params = #test.attr_params<3, 4>}> : i32
  return
}

// -----

func.func @custom_message(%f: f32) {
  // expected-error @below {{'exact' is not supported for kind third}}
  test.rules_attr third %f <{exact}> : f32
  return
}

// -----

func.func @variadic_size(%x: index) {
  // expected-error @below {{the size of 'offsets' must be between 1 and 2 when 'kind' is second, but got 'offsets' with 3 elements}}
  test.rules_operands second [%x, %x, %x] [%x, %x, %x]
  return
}

// -----

func.func @property() {
  // expected-error @below {{'kind' must be first or 'offsets' must be present, but got 'kind' = third}}
  test.rules_operands third [] []
  return
}

// -----

func.func @leaf_error_message(%x: index) {
  // expected-error @below {{expected as many 'offsets' as 'sizes', but got 2 and 1}}
  test.rules_operands first [%x, %x] [%x]
  return
}

// -----

func.func @leaf_summary() {
  // expected-error @below {{failed to verify that 'alignment' is a power of two}}
  test.rules_alloc_shared <{alignment = 3 : i64, size = 64 : i64}>
  return
}

// -----

func.func @deferred_region_rule(%i: i32) {
  // expected-error @below {{expected the terminator to yield 1 values, but it yields 0}}
  %0 = test.rules_loop {
    "test.return"() : () -> ()
  } : i32
  return
}
