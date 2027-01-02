// RUN: mlir-opt -allow-unregistered-dialect %s -split-input-file -verify-diagnostics

// expected-error@+1{{alignment attribute is not a power of 2}}
llvm.mlir.global private @invalid_global_alignment(42 : i64) {alignment = 63} : i64

// -----

llvm.func @ctor() {
  llvm.return
}

// expected-error@+1{{ctors, priorities, and data must have the same number of elements}}
llvm.mlir.global_ctors ctors = [@ctor], priorities = [], data = [#llvm.zero]

// -----

llvm.func @dtor() {
  llvm.return
}

// expected-error@+1{{dtors, priorities, and data must have the same number of elements}}
llvm.mlir.global_dtors dtors = [@dtor], priorities = [0 : i32, 32767 : i32], data = [#llvm.zero]

// -----

// expected-error@+1{{'ctor' does not reference a valid LLVM function}}
llvm.mlir.global_ctors ctors = [@ctor], priorities = [0 : i32], data = [#llvm.zero]

// -----

llvm.func @dtor()

// expected-error@+1{{'dtor' does not have a definition}}
llvm.mlir.global_dtors dtors = [@dtor], priorities = [0 : i32], data = [#llvm.zero]

// -----

llvm.func @dtor() {
  llvm.return
}

// expected-error@+1{{data element must be symbol or #llvm.zero}}
llvm.mlir.global_dtors dtors = [@dtor], priorities = [0 : i32], data = [0 : i32]

////////////////////////////////////////////////////////////////////////////////

// Check that parser errors are properly produced and do not crash the compiler.

// -----

func.func @icmp_non_string(%arg0 : i32, %arg1 : i16) {
  // expected-error@+1 {{expected string}}
  llvm.icmp 42 %arg0, %arg0 : i32
  return
}

// -----

func.func @icmp_wrong_string(%arg0 : i32, %arg1 : i16) {
  // expected-error@+1 {{'foo' is an incorrect value of the 'predicate' attribute}}
  llvm.icmp "foo" %arg0, %arg0 : i32
  return
}

// -----

func.func @alloca_missing_input_result_type(%size : i64) {
  // expected-error@+1 {{expected trailing function type with one argument and one result}}
  llvm.alloca %size x i32 : () -> ()
}

// -----

func.func @alloca_missing_input_type() {
  // expected-error@+1 {{expected trailing function type with one argument and one result}}
  llvm.alloca %size x i32 : () -> (!llvm.ptr)
}

// -----

func.func @alloca_missing_result_type() {
  // expected-error@+1 {{expected trailing function type with one argument and one result}}
  llvm.alloca %size x i32 : (i64) -> ()
}

// -----

func.func @alloca_non_function_type() {
  // expected-error@+1 {{expected trailing function type with one argument and one result}}
  llvm.alloca %size x i32 : !llvm.ptr
}

// -----

func.func @alloca_non_integer_alignment() {
  // expected-error@+1 {{expected integer alignment}}
  llvm.alloca %size x i32 {alignment = 3.0} : !llvm.ptr
}

// -----

func.func @gep_missing_input_result_type(%pos : i64, %base : !llvm.ptr) {
  // expected-error@+1 {{number of operands and types do not match: got 2 operands and 0 types}}
  llvm.getelementptr %base[%pos] : () -> (), i64
}

// -----

func.func @gep_missing_input_type(%pos : i64, %base : !llvm.ptr) {
  // expected-error@+1 {{number of operands and types do not match: got 2 operands and 0 types}}
  llvm.getelementptr %base[%pos] : () -> (!llvm.ptr), i64
}

// -----

func.func @gep_missing_result_type(%pos : i64, %base : !llvm.ptr) {
  // expected-error@+1 {{op requires one result}}
  llvm.getelementptr %base[%pos] : (!llvm.ptr, i64) -> (), i64
}

// -----

func.func @gep_non_function_type(%pos : i64, %base : !llvm.ptr) {
  // expected-error@+1 {{invalid kind of type specified: expected builtin.function, but found '!llvm.ptr'}}
  llvm.getelementptr %base[%pos] : !llvm.ptr
}

// -----

func.func @gep_too_few_dynamic(%base : !llvm.ptr) {
  // expected-error@+1 {{expected as many dynamic indices as specified in 'rawConstantIndices'}}
  %1 = "llvm.getelementptr"(%base) <{elem_type = f32, rawConstantIndices = array<i32: -2147483648>}> : (!llvm.ptr) -> !llvm.ptr
}

// -----

func.func @load_non_llvm_type(%foo : memref<f32>) {
  // expected-error@+1 {{op operand #0 must be LLVM pointer type}}
  llvm.load %foo : memref<f32> -> f32
}

// -----

func.func @load_syncscope(%ptr : !llvm.ptr) {
  // expected-error@below {{expected syncscope to be null for non-atomic access}}
  %1 = "llvm.load"(%ptr) <{syncscope = "singlethread"}> : (!llvm.ptr) -> (f32)
}

// -----

func.func @load_unsupported_ordering(%ptr : !llvm.ptr) {
  // expected-error@below {{unsupported ordering 'release'}}
  %1 = llvm.load %ptr atomic release <alignment = 4> : !llvm.ptr -> f32
}

// -----

func.func @load_unsupported_type(%ptr : !llvm.ptr) {
  // expected-error@below {{unsupported type 'f80' for atomic access}}
  %1 = llvm.load %ptr atomic monotonic <alignment = 16> : !llvm.ptr -> f80
}

// -----

func.func @load_unsupported_type(%ptr : !llvm.ptr) {
  // expected-error@below {{unsupported type 'i1' for atomic access}}
  %1 = llvm.load %ptr atomic monotonic <alignment = 16> : !llvm.ptr -> i1
}

// -----

func.func @load_unsupported_type(%ptr : !llvm.ptr) {
  // expected-error@below {{unsupported type 'i33' for atomic access}}
  %1 = llvm.load %ptr atomic monotonic <alignment = 16> : !llvm.ptr -> i33
}

// -----

func.func @load_unaligned_atomic(%ptr : !llvm.ptr) {
  // expected-error@below {{expected alignment for atomic access}}
  %1 = llvm.load %ptr atomic monotonic : !llvm.ptr -> f32
}

// -----

func.func @load_range_non_integer(%ptr : !llvm.ptr) {
  // expected-error@below {{expected range bitwidth to match the integer (element) result type}}
  %1 = llvm.load %ptr range<i32, 0, 10> : !llvm.ptr -> f32
}

// -----

func.func @load_range_bitwidth_mismatch(%ptr : !llvm.ptr) {
  // expected-error@below {{expected range bitwidth to match the integer (element) result type}}
  %1 = llvm.load %ptr range<i64, 0, 10> : !llvm.ptr -> i32
}

// -----

func.func @load_range_empty_or_full(%ptr : !llvm.ptr) {
  // expected-error@below {{expected range to be neither empty nor full}}
  %1 = llvm.load %ptr range<i32, 5, 5> : !llvm.ptr -> i32
}

// -----

func.func @store_syncscope(%val : f32, %ptr : !llvm.ptr) {
  // expected-error@below {{expected syncscope to be null for non-atomic access}}
  "llvm.store"(%val, %ptr) <{syncscope = "singlethread"}> : (f32, !llvm.ptr) -> ()
}

// -----

func.func @store_unsupported_ordering(%val : f32, %ptr : !llvm.ptr) {
  // expected-error@below {{unsupported ordering 'acquire'}}
  llvm.store %val, %ptr atomic acquire <alignment = 4> : f32, !llvm.ptr
}

// -----

func.func @store_unsupported_type(%val : f80, %ptr : !llvm.ptr) {
  // expected-error@below {{unsupported type 'f80' for atomic access}}
  llvm.store %val, %ptr atomic monotonic <alignment = 16> : f80, !llvm.ptr
}

// -----

func.func @store_unsupported_type(%val : i1, %ptr : !llvm.ptr) {
  // expected-error@below {{unsupported type 'i1' for atomic access}}
  llvm.store %val, %ptr atomic monotonic <alignment = 16> : i1, !llvm.ptr
}

// -----

func.func @store_unsupported_type(%val : i48, %ptr : !llvm.ptr) {
  // expected-error@below {{unsupported type 'i48' for atomic access}}
  llvm.store %val, %ptr atomic monotonic <alignment = 16> : i48, !llvm.ptr
}

// -----

func.func @store_unaligned_atomic(%val : f32, %ptr : !llvm.ptr) {
  // expected-error@below {{expected alignment for atomic access}}
  llvm.store %val, %ptr atomic monotonic : f32, !llvm.ptr
}

// -----

func.func @invalid_call() {
  // expected-error@+1 {{'llvm.call' op must have either a `callee` attribute or at least an operand}}
  "llvm.call"() <{op_bundle_sizes = array<i32>}> : () -> ()
  llvm.return
}

// -----

llvm.func @invalid_invoke() attributes { personality = @__gxx_personality_v0 } {
  // expected-error@+1 {{'llvm.invoke' op must have either a `callee` attribute or at least an operand}}
  "llvm.invoke"()[^bb1, ^bb2] {op_bundle_sizes = array<i32>, operandSegmentSizes = array<i32: 0, 0, 0, 0>} : () -> ()
^bb1:
  llvm.return
^bb2:
  %0 = llvm.landingpad cleanup : !llvm.struct<(ptr, i32)>
  llvm.return
}

llvm.func @__gxx_personality_v0(...) -> i32

// -----

func.func @call_missing_ptr_type(%callee : !llvm.func<i8 (i8)>, %arg : i8) {
  // expected-error@+1 {{expected indirect call to have 2 trailing types}}
  llvm.call %callee(%arg) : (i8) -> (i8)
  llvm.return
}

// -----

func.func private @standard_func_callee()

func.func @call_missing_ptr_type(%arg : i8) {
  // expected-error@+2 {{expected '('}}
  // expected-error@+1 {{expected direct call to have 1 trailing type}}
  llvm.call @standard_func_callee(%arg) : !llvm.ptr, (i8) -> (i8)
  llvm.return
}

// -----

func.func @call_non_pointer_type(%callee : !llvm.func<i8 (i8)>, %arg : i8) {
  // expected-error@+1 {{indirect call expects a pointer as callee: '!llvm.func<i8 (i8)>'}}
  llvm.call %callee(%arg) : !llvm.func<i8 (i8)>, (i8) -> (i8)
  llvm.return
}

// -----

func.func @call_non_function_type(%callee : !llvm.ptr, %arg : i8) {
  // expected-error@+2 {{expected '('}}
  // expected-error@+1 {{expected trailing function type}}
  llvm.call %callee(%arg) : !llvm.ptr, !llvm.func<i8 (i8)>
  llvm.return
}

// -----

func.func @call_void_result_type(%callee : !llvm.ptr, %arg : i8) {
  // expected-error@+1 {{expected a non-void result type}}
  llvm.call %callee(%arg) : !llvm.ptr, (i8) -> (!llvm.void)
  llvm.return
}

// -----

func.func @call_unknown_symbol() {
  // expected-error@+1 {{'llvm.call' op 'missing_callee' does not reference a symbol in the current scope}}
  llvm.call @missing_callee() : () -> ()
  llvm.return
}

// -----

func.func private @standard_func_callee()

func.func @call_non_llvm() {
  // expected-error@+1 {{'llvm.call' op 'standard_func_callee' does not reference a valid LLVM function}}
  llvm.call @standard_func_callee() : () -> ()
  llvm.return
}

// -----

llvm.func @__gxx_personality_v0(...) -> i32

llvm.func @invoke_unknown_symbol() -> i32 attributes { personality = @__gxx_personality_v0 } {
  // expected-error@+1 {{'llvm.invoke' op 'missing_callee' does not reference a symbol in the current scope}}
  %0 = llvm.invoke @missing_callee() to ^bb1 unwind ^bb2 : () -> i32
^bb1:
  llvm.return %0 : i32
^bb2:
  %1 = llvm.landingpad cleanup : !llvm.struct<(ptr, i32)>
  %c = llvm.mlir.constant(0 : i32) : i32
  llvm.return %c : i32
}

// -----

func.func private @standard_func_callee()

llvm.func @__gxx_personality_v0(...) -> i32

llvm.func @invoke_non_llvm() -> i32 attributes { personality = @__gxx_personality_v0 } {
  // expected-error@+1 {{'llvm.invoke' op 'standard_func_callee' does not reference a valid LLVM function, IFunc, or alias}}
  %0 = llvm.invoke @standard_func_callee() to ^bb1 unwind ^bb2 : () -> i32
^bb1:
  llvm.return %0 : i32
^bb2:
  %1 = llvm.landingpad cleanup : !llvm.struct<(ptr, i32)>
  %c = llvm.mlir.constant(0 : i32) : i32
  llvm.return %c : i32
}

// -----

llvm.func @foo(i32) -> i32
llvm.func @__gxx_personality_v0(...) -> i32

llvm.func @invoke_result_mismatch(%arg0: i32) -> i64 attributes { personality = @__gxx_personality_v0 } {
  // expected-error@+1 {{'llvm.invoke' op result type mismatch: 'i64' != 'i32'}}
  %0 = llvm.invoke @foo(%arg0) to ^bb1 unwind ^bb2 : (i32) -> i64
^bb1:
  llvm.return %0 : i64
^bb2:
  %1 = llvm.landingpad cleanup : !llvm.struct<(ptr, i32)>
  %c = llvm.mlir.constant(0 : i64) : i64
  llvm.return %c : i64
}

// -----

llvm.func @foo(i32) -> i32
llvm.func @__gxx_personality_v0(...) -> i32

llvm.func @invoke_arg_mismatch(%arg0: i64) -> i32 attributes { personality = @__gxx_personality_v0 } {
  // expected-error@+1 {{'llvm.invoke' op operand type mismatch: expected operand type 'i32', but provided 'i64' for operand number 0}}
  %0 = llvm.invoke @foo(%arg0) to ^bb1 unwind ^bb2 : (i64) -> i32
^bb1:
  llvm.return %0 : i32
^bb2:
  %1 = llvm.landingpad cleanup : !llvm.struct<(ptr, i32)>
  %c = llvm.mlir.constant(0 : i32) : i32
  llvm.return %c : i32
}

// -----

llvm.func @bar() -> ()
llvm.func @__gxx_personality_v0(...) -> i32

llvm.func @invoke_void_with_result() -> i32 attributes { personality = @__gxx_personality_v0 } {
  // expected-error@+1 {{'llvm.invoke' op calling function with void result must not produce values}}
  %0 = llvm.invoke @bar() to ^bb1 unwind ^bb2 : () -> i32
^bb1:
  llvm.return %0 : i32
^bb2:
  %1 = llvm.landingpad cleanup : !llvm.struct<(ptr, i32)>
  %c = llvm.mlir.constant(0 : i32) : i32
  llvm.return %c : i32
}

// -----

llvm.func @variadic(...)
llvm.func @__gxx_personality_v0(...) -> i32

llvm.func @invoke_vararg_missing_type(%arg0: i32) -> i32 attributes { personality = @__gxx_personality_v0 } {
  // expected-error@+1 {{'llvm.invoke' op missing var_callee_type attribute for vararg call}}
  %0 = llvm.invoke @variadic(%arg0) to ^bb1 unwind ^bb2 : (i32) -> i32
^bb1:
  llvm.return %0 : i32
^bb2:
  %1 = llvm.landingpad cleanup : !llvm.struct<(ptr, i32)>
  %c = llvm.mlir.constant(0 : i32) : i32
  llvm.return %c : i32
}

// -----

llvm.func @__gxx_personality_v0(...) -> i32

llvm.func @invoke_indirect_non_ptr(%arg0: i32, %arg1: i32) -> i32 attributes { personality = @__gxx_personality_v0 } {
  // expected-error@+1 {{'llvm.invoke' op indirect call expects a pointer as callee: 'i32'}}
  %0 = llvm.invoke %arg0(%arg1) to ^bb1 unwind ^bb2 : i32, (i32) -> i32
^bb1:
  llvm.return %0 : i32
^bb2:
  %1 = llvm.landingpad cleanup : !llvm.struct<(ptr, i32)>
  %c = llvm.mlir.constant(0 : i32) : i32
  llvm.return %c : i32
}

// -----

func.func @call_non_llvm_arg(%arg0 : tensor<*xi32>) {
  // expected-error@+1 {{'llvm.call' op operand #0 must be variadic of LLVM dialect-compatible type}}
  "llvm.call"(%arg0) <{operandSegmentSizes = array<i32: 1, 0>, op_bundle_sizes = array<i32>}> : (tensor<*xi32>) -> ()
  llvm.return
}

// -----

func.func @call_non_llvm_res(%callee : !llvm.ptr) {
  // expected-error@+1 {{'llvm.call' op result #0 must be LLVM dialect-compatible type}}
  llvm.call %callee() : !llvm.ptr, () -> (tensor<*xi32>)
  llvm.return
}

// -----

llvm.func @callee_func(i8) -> ()

func.func @callee_arg_mismatch(%arg0 : i32) {
  // expected-error@+1 {{'llvm.call' op operand type mismatch: expected operand type 'i8', but provided 'i32' for operand number 0}}
  llvm.call @callee_func(%arg0) : (i32) -> ()
  llvm.return
}

// -----

llvm.func @callee_func() -> (i8)

func.func @callee_return_mismatch() {
  // expected-error@+1 {{'llvm.call' op result type mismatch: 'i32' != 'i8'}}
  %res = llvm.call @callee_func() : () -> (i32)
  llvm.return
}

// -----

func.func @call_too_many_results(%callee : !llvm.ptr) {
  // expected-error@+1 {{expected function with 0 or 1 result}}
  llvm.call %callee() : !llvm.ptr, () -> (i32, i32)
  llvm.return
}

// -----

llvm.func @void_func_result(%arg0: i32) {
  // expected-error@below {{expected no operands}}
  // expected-note@above {{when returning from function}}
  llvm.return %arg0: i32
}

// -----

llvm.func @non_void_func_no_result() -> i32 {
  // expected-error@below {{expected 1 operand}}
  // expected-note@above {{when returning from function}}
  llvm.return
}

// -----

llvm.func @func_result_mismatch(%arg0: f32) -> i32 {
  // expected-error@below {{mismatching result types}}
  // expected-note@above {{when returning from function}}
  llvm.return %arg0 : f32
}

// -----

func.func @constant_wrong_type() {
  // expected-error@+1 {{only supports integer, float, string or elements attributes}}
  llvm.mlir.constant(@constant_wrong_type) : !llvm.ptr
}

// -----

func.func @constant_wrong_type_string() {
  // expected-error@below {{expected array type of 3 i8 elements for the string constant}}
  llvm.mlir.constant("foo") : !llvm.ptr
}

// -----

llvm.func @array_attribute_one_element() -> !llvm.struct<(f64, f64)> {
  // expected-error @+1 {{expected array attribute of size 2}}
  %0 = llvm.mlir.constant([1.0 : f64]) : !llvm.struct<(f64, f64)>
  llvm.return %0 : !llvm.struct<(f64, f64)>
}

// -----

llvm.func @array_attribute_two_different_types() -> !llvm.struct<(f64, f64)> {
  // expected-error @+1 {{struct element at index 1 is of wrong type}}
  %0 = llvm.mlir.constant([1.0 : f64, 1.0 : f32]) : !llvm.struct<(f64, f64)>
  llvm.return %0 : !llvm.struct<(f64, f64)>
}

// -----

llvm.func @struct_wrong_attribute_type() -> !llvm.struct<(f64, f64)> {
  // expected-error @+1 {{expected array attribute for struct type}}
  %0 = llvm.mlir.constant(1.0 : f64) : !llvm.struct<(f64, f64)>
  llvm.return %0 : !llvm.struct<(f64, f64)>
}

// -----

llvm.func @struct_one_element() -> !llvm.struct<(f64)> {
  // expected-error @+1 {{expected array attribute of size 1}}
  %0 = llvm.mlir.constant([1.0 : f64, 1.0 : f64]) : !llvm.struct<(f64)>
  llvm.return %0 : !llvm.struct<(f64)>
}

// -----

llvm.func @struct_two_different_elements() -> !llvm.struct<(f64, f32)> {
  // expected-error @+1 {{struct element at index 1 is of wrong type}}
  %0 = llvm.mlir.constant([1.0 : f64, 1.0 : f64]) : !llvm.struct<(f64, f32)>
  llvm.return %0 : !llvm.struct<(f64, f32)>
}

// -----

llvm.func @struct_wrong_element_types() -> !llvm.struct<(!llvm.array<2 x f64>, !llvm.array<2 x f64>)> {
  // expected-error @+1 {{expected struct element types to be floating point type or integer type}}
  %0 = llvm.mlir.constant([dense<[1.0, 1.0]> : tensor<2xf64>, dense<[1.0, 1.0]> : tensor<2xf64>]) : !llvm.struct<(!llvm.array<2 x f64>, !llvm.array<2 x f64>)>
  llvm.return %0 : !llvm.struct<(!llvm.array<2 x f64>, !llvm.array<2 x f64>)>
}

// -----

llvm.func @const_wrong_number_of_elements() -> vector<5xf64> {
  // expected-error @+1{{type and attribute have a different number of elements: 5 vs. 2}}
  %0 = llvm.mlir.constant(dense<[1.0, 1.0]> : tensor<2xf64>) : vector<5xf64>
  llvm.return %0 : vector<5xf64>
}

// -----

llvm.func @scalable_vec_requires_splat() -> vector<[4]xf64> {
  // expected-error @+1{{scalable vector type requires a splat attribute}}
  %0 = llvm.mlir.constant(dense<[1.0, 1.0, 2.0, 2.0]> : tensor<4xf64>) : vector<[4]xf64>
  llvm.return %0 : vector<[4]xf64>
}


// -----

llvm.func @int_attr_requires_int_type() -> f32 {
  // expected-error @below{{expected integer type}}
  %0 = llvm.mlir.constant(1 : index) : f32
  llvm.return %0 : f32
}

// -----

llvm.func @vector_int_attr_requires_int_type() -> vector<2xf32> {
  // expected-error @below{{expected integer element type}}
  %0 = llvm.mlir.constant(dense<[1, 2]> : vector<2xi32>) : vector<2xf32>
  llvm.return %0 : vector<2xf32>
}

// -----

llvm.func @int_attr_and_type_required_same_index() -> i64 {
  // expected-error @below{{attribute and type have different integer types: 'index' vs. 'i64'}}
  %0 = llvm.mlir.constant(1 : index) : i64
  llvm.return %0 : i64
}

// -----

llvm.func @int_attr_and_type_required_same_width() -> i16 {
  // expected-error @below{{attribute and type have different integer types: 'i8' vs. 'i16'}}
  %0 = llvm.mlir.constant(1 : i8) : i16
  llvm.return %0 : i16
}

// -----

llvm.func @int_attr_and_type_required_same_signedness() -> i32 {
  // expected-error @below{{attribute and type have different integer types: 'ui32' vs. 'i32'}}
  %0 = llvm.mlir.constant(1 : ui32) : i32
  llvm.return %0 : i32
}

// -----

llvm.func @vector_int_attr_and_type_required_same_index() -> vector<2xi64> {
  // expected-error @below{{attribute and type have different integer element types: 'index' vs. 'i64'}}
  %0 = llvm.mlir.constant(dense<[1, 2]> : vector<2xindex>) : vector<2xi64>
  llvm.return %0 : vector<2xi64>
}

// -----

llvm.func @vector_int_attr_and_type_required_same_width() -> vector<2xi64> {
  // expected-error @below{{attribute and type have different integer element types: 'i32' vs. 'i64'}}
  %0 = llvm.mlir.constant(dense<[1, 2]> : vector<2xi32>) : vector<2xi64>
  llvm.return %0 : vector<2xi64>
}

// -----

llvm.func @scalable_vector_int_attr_and_type_required_same() -> vector<[2]xi64> {
  // expected-error @below{{attribute and type have different integer element types: 'i32' vs. 'i64'}}
  %0 = llvm.mlir.constant(dense<1> : vector<2xi32>) : vector<[2]xi64>
  llvm.return %0 : vector<[2]xi64>
}

// -----

llvm.func @array_int_attr_and_type_required_same() -> !llvm.array<2 x i64> {
  // expected-error @below{{attribute and type have different integer element types: 'i32' vs. 'i64'}}
  %0 = llvm.mlir.constant(dense<[1, 2]> : tensor<2xi32>) : !llvm.array<2 x i64>
  llvm.return %0 : !llvm.array<2 x i64>
}

// -----

llvm.func @float_attr_and_type_required_same() -> f16 {
  // expected-error @below{{attribute and type have different float semantics}}
  %cst = llvm.mlir.constant(1.0 : bf16) : f16
  llvm.return %cst : f16
}

// -----

llvm.func @vector_float_attr_and_type_required_same() -> vector<2xf16> {
  // expected-error @below{{attribute and type have different float semantics}}
  %cst = llvm.mlir.constant(dense<[1.0, 2.0]> : vector<2xbf16>) : vector<2xf16>
  llvm.return %cst : vector<2xf16>
}

// -----

llvm.func @incompatible_integer_type_for_float_attr() -> i32 {
  // expected-error @below{{expected integer type of width 16}}
  %cst = llvm.mlir.constant(1.0 : f16) : i32
  llvm.return %cst : i32
}

// -----

llvm.func @vector_incompatible_integer_type_for_float_attr() -> vector<2xi8> {
  // expected-error @below{{expected integer type of width 16}}
  %cst = llvm.mlir.constant(dense<[1.0, 2.0]> : vector<2xf16>) : vector<2xi8>
  llvm.return %cst : vector<2xi8>
}

// -----

llvm.func @vector_with_non_vector_type() -> f32 {
  // expected-error @below{{expected vector or array type}}
  %cst = llvm.mlir.constant(dense<100.0> : vector<1xf64>) : f32
  llvm.return %cst : f32
}

// -----

llvm.func @array_attr_with_invalid_type() -> i32 {
  // expected-error @below{{expected array or struct type for array attribute}}
  %0 = llvm.mlir.constant([1 : i32]) : i32
  llvm.return %0 : i32
}

// -----

llvm.func @elements_attribute_incompatible_nested_array_struct1_type() -> !llvm.array<2 x array<2 x array<2 x struct<(i32)>>>> {
  // expected-error @below{{expected integer element type for integer elements attribute}}
  %0 = llvm.mlir.constant(dense<[[[1, 2], [3, 4]], [[42, 43], [44, 45]]]> : tensor<2x2x2xi32>) : !llvm.array<2 x array<2 x array<2 x struct<(i32)>>>>
  llvm.return %0 : !llvm.array<2 x array<2 x array<2 x struct<(i32)>>>>
}

// -----

llvm.func @elements_attribute_incompatible_nested_array_struct3_type() -> !llvm.array<2 x array<2 x array<2 x struct<(i32, i32, i32)>>>> {
  // expected-error @below{{expected integer element type for integer elements attribute}}
  %0 = llvm.mlir.constant(dense<[[[1, 2], [3, 4]], [[42, 43], [44, 45]]]> : tensor<2x2x2xi32>) : !llvm.array<2 x array<2 x array<2 x struct<(i32, i32, i32)>>>>
  llvm.return %0 : !llvm.array<2 x array<2 x array<2 x struct<(i32, i32, i32)>>>>
}

// -----

llvm.func @invalid_struct_element_type() -> !llvm.struct<(f64, array<2 x i32>)> {
  // expected-error @below{{expected struct element types to be floating point type or integer type}}
  %0 = llvm.mlir.constant([1.0 : f64, dense<[1, 2]> : tensor<2xi32>]) : !llvm.struct<(f64, array<2 x i32>)>
  llvm.return %0 : !llvm.struct<(f64, array<2 x i32>)>
}

// -----

llvm.func @wrong_struct_element_attr_type() -> !llvm.struct<(f64, f64)> {
  // expected-error @below{{expected element of array attribute to be floating point or integer}}
  %0 = llvm.mlir.constant([dense<[1, 2]> : tensor<2xi32>, 2.0 : f64]) : !llvm.struct<(f64, f64)>
  llvm.return %0 : !llvm.struct<(f64, f64)>
}

// -----

llvm.func @struct_wrong_attribute_element_type() -> !llvm.struct<(f64, f64)> {
  // expected-error @below{{struct element at index 0 is of wrong type}}
  %0 = llvm.mlir.constant([1.0 : f32, 1.0 : f32]) : !llvm.struct<(f64, f64)>
  llvm.return %0 : !llvm.struct<(f64, f64)>
}

// -----

func.func @insertvalue_non_llvm_type(%a : i32, %b : i32) {
  // expected-error@+2 {{expected LLVM IR Dialect type}}
  llvm.insertvalue %a, %b[0] : tensor<*xi32>
}

// -----

func.func @insertvalue_struct_out_of_bounds() {
  // expected-error@+2 {{position out of bounds}}
  llvm.insertvalue %a, %b[1] : !llvm.struct<(i32)>
}

// -----

func.func @insertvalue_array_out_of_bounds() {
  // expected-error@+2 {{position out of bounds}}
  llvm.insertvalue %a, %b[1] : !llvm.array<1 x i32>
}

// -----

func.func @insertvalue_wrong_nesting() {
  // expected-error@+2 {{expected LLVM IR structure/array type}}
  llvm.insertvalue %a, %b[0,0] : !llvm.struct<(i32)>
}

// -----

func.func @insertvalue_invalid_type(%a : !llvm.array<1 x i32>) -> !llvm.array<1 x i32> {
  // expected-error@+1 {{'llvm.insertvalue' op Type mismatch: cannot insert '!llvm.array<1 x i32>' into '!llvm.array<1 x i32>'}}
  %b = "llvm.insertvalue"(%a, %a) <{position = array<i64: 0>}> : (!llvm.array<1 x i32>, !llvm.array<1 x i32>) -> !llvm.array<1 x i32>
  return %b : !llvm.array<1 x i32>
}

// -----

func.func @extractvalue_invalid_type(%a : !llvm.array<4 x vector<8xf32>>) -> !llvm.array<4 x vector<8xf32>> {
  // expected-error@+1 {{'llvm.extractvalue' op Type mismatch: extracting from '!llvm.array<4 x vector<8xf32>>' should produce 'vector<8xf32>' but this op returns '!llvm.array<4 x vector<8xf32>>'}}
  %b = "llvm.extractvalue"(%a) <{position = array<i64: 1>}>
            : (!llvm.array<4 x vector<8xf32>>) -> !llvm.array<4 x vector<8xf32>>
  return %b : !llvm.array<4 x vector<8xf32>>
}

// -----

func.func @extractvalue_non_llvm_type(%a : i32, %b : tensor<*xi32>) {
  // expected-error@+2 {{expected LLVM IR Dialect type}}
  llvm.extractvalue %b[0] : tensor<*xi32>
}

// -----

func.func @extractvalue_struct_out_of_bounds() {
  // expected-error@+2 {{position out of bounds}}
  llvm.extractvalue %b[1] : !llvm.struct<(i32)>
}

// -----

func.func @extractvalue_array_out_of_bounds() {
  // expected-error@+2 {{position out of bounds}}
  llvm.extractvalue %b[1] : !llvm.array<1 x i32>
}

// -----

func.func @extractvalue_wrong_nesting() {
  // expected-error@+2 {{expected LLVM IR structure/array type}}
  llvm.extractvalue %b[0,0] : !llvm.struct<(i32)>
}

// -----

func.func @invalid_vector_type_1(%arg0: vector<4xf32>, %arg1: i32, %arg2: f32) {
  // expected-error@+1 {{invalid kind of type specified: expected builtin.vector, but found 'f32'}}
  %0 = llvm.extractelement %arg2[%arg1 : i32] : f32
}

// -----

func.func @invalid_vector_type_2(%arg0: vector<4xf32>, %arg1: i32, %arg2: f32) {
  // expected-error@+1 {{invalid kind of type specified: expected builtin.vector, but found 'f32'}}
  %0 = llvm.insertelement %arg2, %arg2[%arg1 : i32] : f32
}

// -----

func.func @invalid_vector_type_3(%arg0: vector<4xf32>, %arg1: i32, %arg2: f32) {
  // expected-error@+1 {{invalid kind of type specified: expected builtin.vector, but found 'f32'}}
  %0 = llvm.shufflevector %arg2, %arg2 [0, 0, 0, 0, 7] : f32
}

// -----

func.func @invalid_vector_type_4(%a : vector<4xf32>, %idx : i32) -> vector<4xf32> {
  // expected-error@+1 {{failed to verify that result type matches vector element type}}
  %b = "llvm.extractelement"(%a, %idx) : (vector<4xf32>, i32) -> vector<4xf32>
  return %b : vector<4xf32>
}

// -----

func.func @invalid_vector_type_5(%a : vector<4xf32>, %idx : i32) -> vector<4xf32> {
  // expected-error@+1 {{failed to verify that argument type matches vector element type}}
  %b = "llvm.insertelement"(%a, %a, %idx) : (vector<4xf32>, vector<4xf32>, i32) -> vector<4xf32>
  return %b : vector<4xf32>
}

// -----

func.func @zero_non_llvm_type() {
  // expected-error@+1 {{'llvm.mlir.zero' op result #0 must be LLVM dialect-compatible type, but got 'tensor<4xi32>'}}
  llvm.mlir.zero : tensor<4xi32>
}

// -----

func.func @nvvm_invalid_shfl_pred_1(%arg0 : i32, %arg1 : i32, %arg2 : i32, %arg3 : i32) {
  // expected-error@+1 {{expected return type to be a two-element struct}}
  %0 = nvvm.shfl.sync bfly %arg0, %arg3, %arg1, %arg2  return_value_and_is_valid : i32 -> i32
}

// -----

func.func @nvvm_invalid_shfl_pred_2(%arg0 : i32, %arg1 : i32, %arg2 : i32, %arg3 : i32) {
  // expected-error@+1 {{expected return type to be a two-element struct}}
  %0 = nvvm.shfl.sync bfly %arg0, %arg3, %arg1, %arg2  return_value_and_is_valid : i32 -> !llvm.struct<(i32)>
}

// -----

func.func @nvvm_invalid_shfl_pred_3(%arg0 : i32, %arg1 : i32, %arg2 : i32, %arg3 : i32) {
  // expected-error@+1 {{expected second element in the returned struct to be of type 'i1' but got 'i32' instead}}
  %0 = nvvm.shfl.sync bfly %arg0, %arg3, %arg1, %arg2  return_value_and_is_valid : i32 -> !llvm.struct<(i32, i32)>
}

// -----

func.func @nvvm_invalid_mma_0(%a0 : f16, %a1 : f16,
                         %b0 : vector<2xf16>, %b1 : vector<2xf16>,
                         %c0 : f32, %c1 : f32, %c2 : f32, %c3 : f32,
                         %c4 : f32, %c5 : f32, %c6 : f32, %c7 : f32) -> !llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f32)> {
  // expected-error@+1 {{Could not match types for the A operands; expected one of 2xvector<2xf16> but got f16, f16}}
  %0 = nvvm.mma.sync A[%a0, %a1] B[%b0, %b1] C[%c0, %c1, %c2, %c3, %c4, %c5, %c6, %c7]
     shape = <m = 8, n = 8, k = 4>, layout_a = row, layout_b = col : (f16, vector<2xf16>, f32) -> !llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f32)>
  llvm.return %0 : !llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f32)>
}

// -----

func.func @nvvm_invalid_mma_1(%a0 : vector<2xf16>, %a1 : vector<2xf16>,
                         %b0 : vector<2xf16>, %b1 : vector<2xf16>,
                         %c0 : f32, %c1 : f32, %c2 : f32, %c3 : f32,
                         %c4 : f32, %c5 : f32, %c6 : f32, %c7 : f32) -> !llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f16)> {
  // expected-error@+1 {{Could not match allowed types for the result; expected one of !llvm.struct<(vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>)>, !llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f32)> but got !llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f16)>}}
  %0 = nvvm.mma.sync A[%a0, %a1] B[%b0, %b1] C[%c0, %c1, %c2, %c3, %c4, %c5, %c6, %c7]
     shape = <m = 8, n = 8, k = 4>, layout_a = row, layout_b = col : (vector<2xf16>, vector<2xf16>, f32) -> !llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f16)>
  llvm.return %0 : !llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f16)>
}

// -----

func.func @nvvm_invalid_mma_2(%a0 : vector<2xf16>, %a1 : vector<2xf16>,
                         %b0 : vector<2xf16>, %b1 : vector<2xf16>,
                         %c0 : f32, %c1 : f32, %c2 : f32, %c3 : f32,
                         %c4 : f32, %c5 : f32, %c6 : f32, %c7 : f32) -> !llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f32)> {
  // expected-error@+2 {{missing required property 'layoutA'}}
  %0 = nvvm.mma.sync A[%a0, %a1] B[%b0, %b1] C[%c0, %c1, %c2, %c3, %c4, %c5, %c6, %c7]
     shape = <m = 8, n = 8, k = 4>: (vector<2xf16>, vector<2xf16>, f32) -> !llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f32)>
  llvm.return %0 : !llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f32)>
}

// -----

func.func @nvvm_invalid_mma_3(%a0 : vector<2xf16>, %a1 : vector<2xf16>,
                         %b0 : vector<2xf16>, %b1 : vector<2xf16>,
                         %c0 : vector<2xf16>, %c1 : vector<2xf16>) -> !llvm.struct<(vector<2xf16>, vector<2xf16>)> {
  // expected-error@+1 {{unimplemented variant for MMA shape <8, 8, 16>}}
  %0 = nvvm.mma.sync A[%a0, %a1] B[%b0, %b1] C[%c0, %c1]  shape = <m = 8, n = 8, k = 16>, layout_a = row, layout_b = col : (vector<2xf16>, vector<2xf16>, vector<2xf16>) -> !llvm.struct<(vector<2xf16>, vector<2xf16>)>
  llvm.return %0 : !llvm.struct<(vector<2xf16>, vector<2xf16>)>
}

// -----

func.func @nvvm_invalid_mma_8(%a0 : i32, %a1 : i32,
                               %b0 : i32,
                               %c0 : i32, %c1 : i32, %c2 : i32, %c3 : i32) -> !llvm.struct<(i32, i32, i32, i32)> {
  // expected-error@+1 {{op requires b1Op attribute}}
  %0 = nvvm.mma.sync A[%a0, %a1] B[%b0] C[%c0, %c1, %c2, %c3]
     shape = <m = 16, n = 8, k = 128>, layout_a = row, layout_b = col, multiplicand_a_ptx_type = b1, multiplicand_b_ptx_type = b1 : (i32, i32, i32) -> !llvm.struct<(i32,i32,i32,i32)>
  llvm.return %0 : !llvm.struct<(i32,i32,i32,i32)>
}

// -----

// f32 return type, f16 accumulate type
llvm.func @nvvm_mma_m16n8k16_f32_f16(%a0 : vector<2xf16>, %a1 : vector<2xf16>,
                                     %a2 : vector<2xf16>, %a3 : vector<2xf16>,
                                     %b0 : vector<2xf16>, %b1 : vector<2xf16>,
                                     %c0 : vector<2xf16>, %c1 : vector<2xf16>) -> !llvm.struct<(f32, f32, f32, f32)> {
  // C and D should have the same type according to PTX ISA
  // expected-error@+1 {{'nvvm.mma.sync' op ctype does not match dtype}}
  %0 = nvvm.mma.sync A[%a0, %a1, %a2, %a3] B[%b0, %b1] C[%c0, %c1]
     shape = <m = 16, n = 8, k = 16>, layout_a = row, layout_b = col : (vector<2xf16>, vector<2xf16>, vector<2xf16>) -> !llvm.struct<(f32, f32, f32, f32)>
  llvm.return %0 : !llvm.struct<(f32, f32, f32, f32)>
}

// -----

// f16 return type, f32 accumulate type
llvm.func @nvvm_mma_m16n8k16_f16_f32(%a0 : vector<2xf16>, %a1 : vector<2xf16>,
                                     %a2 : vector<2xf16>, %a3 : vector<2xf16>,
                                     %b0 : vector<2xf16>, %b1 : vector<2xf16>,
                                     %c0 : f32, %c1 : f32, %c2 : f32, %c3 : f32) -> !llvm.struct<(vector<2xf16>, vector<2xf16>)> {
  // C and D should have the same type according to PTX ISA
  // expected-error@+1 {{'nvvm.mma.sync' op ctype does not match dtype}}
  %0 = nvvm.mma.sync A[%a0, %a1, %a2, %a3] B[%b0, %b1] C[%c0, %c1, %c2, %c3]
     shape = <m = 16, n = 8, k = 16>, layout_a = row, layout_b = col : (vector<2xf16>, vector<2xf16>, f32) -> !llvm.struct<(vector<2xf16>, vector<2xf16>)>
  llvm.return %0 : !llvm.struct<(vector<2xf16>, vector<2xf16>)>
}

// -----

func.func @atomicrmw_mismatched_operands(%f32_ptr : !llvm.ptr, %f32 : f32) {
  // expected-error@+1 {{op failed to verify that result #0 and operand #1 have the same type}}
  %0 = "llvm.atomicrmw"(%f32_ptr, %f32) <{bin_op=11, ordering=1}> : (!llvm.ptr, f32) -> i32
  llvm.return
}

// -----

func.func @atomicrmw_expected_float(%i32_ptr : !llvm.ptr, %i32 : i32) {
  // expected-error@+1 {{expected LLVM IR floating point type}}
  %0 = llvm.atomicrmw fadd %i32_ptr, %i32 unordered : !llvm.ptr, i32
  llvm.return
}

// -----

func.func @atomicrmw_scalable_vector(%ptr : !llvm.ptr, %f32_vec : vector<[2]xf32>) {
  // expected-error@+1 {{'val' must be floating point LLVM type or LLVM pointer type or signless integer or LLVM dialect-compatible fixed-length vector type}}
  %0 = llvm.atomicrmw fadd %ptr, %f32_vec unordered : !llvm.ptr, vector<[2]xf32>
  llvm.return
}

// -----

func.func @atomicrmw_vector_expected_float(%ptr : !llvm.ptr, %i32_vec : vector<3xi32>) {
  // expected-error@+1 {{expected LLVM IR floating point type for vector element}}
  %0 = llvm.atomicrmw fadd %ptr, %i32_vec unordered : !llvm.ptr, vector<3xi32>
  llvm.return
}

// -----

func.func @atomicrmw_unexpected_xchg_type(%i1_ptr : !llvm.ptr, %i1 : i1) {
  // expected-error@+1 {{unexpected LLVM IR type for 'xchg' bin_op}}
  %0 = llvm.atomicrmw xchg %i1_ptr, %i1 unordered : !llvm.ptr, i1
  llvm.return
}

// -----

func.func @atomicrmw_expected_int(%f32_ptr : !llvm.ptr, %f32 : f32) {
  // expected-error@+1 {{expected LLVM IR integer type}}
  %0 = llvm.atomicrmw max %f32_ptr, %f32 unordered : !llvm.ptr, f32
  llvm.return
}

// -----

func.func @atomicrmw_expected_float_ignore_denormal_mode(%i32_ptr : !llvm.ptr, %i32 : i32) {
  // expected-error@+1 {{expected floating-point operation with 'ignore_denormal_mode'}}
  %0 = llvm.atomicrmw ignore_denormal_mode add %i32_ptr, %i32 monotonic : !llvm.ptr, i32
  llvm.return
}

// -----

func.func @cmpxchg_mismatched_value_operands(%ptr : !llvm.ptr, %i32 : i32, %i64 : i64) {
  // expected-error@+1 {{op failed to verify that operand #1 and operand #2 have the same type}}
  %0 = "llvm.cmpxchg"(%ptr, %i32, %i64) <{success_ordering=2,failure_ordering=2}> : (!llvm.ptr, i32, i64) -> !llvm.struct<(i32, i1)>
  llvm.return
}

// -----

func.func @cmpxchg_mismatched_result(%ptr : !llvm.ptr, %i64 : i64) {
  // expected-error@+1 {{op failed to verify that result #0 has an LLVM struct type consisting of the type of operand #2 and a bool}}
  %0 = "llvm.cmpxchg"(%ptr, %i64, %i64) <{success_ordering=2,failure_ordering=2}> : (!llvm.ptr, i64, i64) -> !llvm.struct<(i64, i64)>
  llvm.return
}

// -----

func.func @cmpxchg_unexpected_type(%i1_ptr : !llvm.ptr, %i1 : i1) {
  // expected-error@+1 {{unexpected LLVM IR type}}
  %0 = llvm.cmpxchg %i1_ptr, %i1, %i1 monotonic monotonic : !llvm.ptr, i1
  llvm.return
}

// -----

func.func @cmpxchg_at_least_monotonic_success(%i32_ptr : !llvm.ptr, %i32 : i32) {
  // expected-error@+1 {{ordering must be at least 'monotonic'}}
  %0 = llvm.cmpxchg %i32_ptr, %i32, %i32 unordered monotonic : !llvm.ptr, i32
  llvm.return
}

// -----

func.func @cmpxchg_at_least_monotonic_failure(%i32_ptr : !llvm.ptr, %i32 : i32) {
  // expected-error@+1 {{ordering must be at least 'monotonic'}}
  %0 = llvm.cmpxchg %i32_ptr, %i32, %i32 monotonic unordered : !llvm.ptr, i32
  llvm.return
}

// -----

func.func @cmpxchg_failure_release(%i32_ptr : !llvm.ptr, %i32 : i32) {
  // expected-error@+1 {{failure ordering cannot be 'release' or 'acq_rel'}}
  %0 = llvm.cmpxchg %i32_ptr, %i32, %i32 acq_rel release : !llvm.ptr, i32
  llvm.return
}

// -----

func.func @cmpxchg_failure_acq_rel(%i32_ptr : !llvm.ptr, %i32 : i32) {
  // expected-error@+1 {{failure ordering cannot be 'release' or 'acq_rel'}}
  %0 = llvm.cmpxchg %i32_ptr, %i32, %i32 acq_rel acq_rel : !llvm.ptr, i32
  llvm.return
}

// -----

llvm.func @foo(i32) -> i32
llvm.func @__gxx_personality_v0(...) -> i32

llvm.func @bad_landingpad(%arg0: !llvm.ptr) -> i32 attributes { personality = @__gxx_personality_v0} {
  %0 = llvm.mlir.constant(3 : i32) : i32
  %1 = llvm.mlir.constant(2 : i32) : i32
  %2 = llvm.invoke @foo(%1) to ^bb1 unwind ^bb2 : (i32) -> i32
^bb1:  // pred: ^bb0
  llvm.return %1 : i32
^bb2:  // pred: ^bb0
  // expected-error@+1 {{clause #0 is not a known constant - null, addressof, bitcast}}
  %3 = llvm.landingpad cleanup (catch %1 : i32) (catch %arg0 : !llvm.ptr) : !llvm.struct<(ptr, i32)>
  llvm.return %0 : i32
}

// -----

llvm.func @foo(i32) -> i32
llvm.func @__gxx_personality_v0(...) -> i32

llvm.func @caller(%arg0: i32) -> i32 attributes { personality = @__gxx_personality_v0} {
  %0 = llvm.mlir.constant(1 : i32) : i32
  %1 = llvm.alloca %0 x !llvm.ptr : (i32) -> !llvm.ptr
  // expected-note@+1 {{global addresses expected as operand to bitcast used in clauses for landingpad}}
  %2 = llvm.bitcast %1 : !llvm.ptr to !llvm.ptr
  %3 = llvm.invoke @foo(%0) to ^bb1 unwind ^bb2 : (i32) -> i32
^bb1: // pred: ^bb0
  llvm.return %0 : i32
^bb2: // pred: ^bb0
  // expected-error@+1 {{constant clauses expected}}
  %5 = llvm.landingpad (catch %2 : !llvm.ptr) : !llvm.struct<(ptr, i32)>
  llvm.return %0 : i32
}

// -----

llvm.func @foo(i32) -> i32
llvm.func @__gxx_personality_v0(...) -> i32

llvm.func @caller(%arg0: i32) -> i32 attributes { personality = @__gxx_personality_v0} {
  %0 = llvm.mlir.constant(1 : i32) : i32
  %1 = llvm.invoke @foo(%0) to ^bb1 unwind ^bb2 : (i32) -> i32
^bb1: // pred: ^bb0
  llvm.return %0 : i32
^bb2: // pred: ^bb0
  // expected-error@+1 {{landingpad instruction expects at least one clause or cleanup attribute}}
  %2 = llvm.landingpad : !llvm.struct<(ptr, i32)>
  llvm.return %0 : i32
}

// -----

llvm.func @foo(i32) -> i32
llvm.func @__gxx_personality_v0(...) -> i32

// expected-error@below {{'llvm.resume' should have a consistent input type inside a function}}
llvm.func @caller(%arg0: i32) -> i32 attributes { personality = @__gxx_personality_v0 } {
  %0 = llvm.invoke @foo(%arg0) to ^bb1 unwind ^bb2 : (i32) -> i32
^bb1:
  %1 = llvm.invoke @foo(%0) to ^bb3 unwind ^bb4 : (i32) -> i32
^bb2:
  %2 = llvm.landingpad cleanup : !llvm.struct<(ptr, i32)>
  llvm.resume %0 : i32
^bb3:
  llvm.return %1 : i32
^bb4:
  %3 = llvm.landingpad cleanup : !llvm.struct<(ptr, i32)>
  llvm.resume %3 : !llvm.struct<(ptr, i32)>
}

// -----

llvm.func @foo(i32) -> i32
llvm.func @__gxx_personality_v0(...) -> i32

// expected-error@below {{'llvm.landingpad' should have a consistent result type inside a function}}
llvm.func @caller(%arg0: i32) -> i32 attributes { personality = @__gxx_personality_v0 } {
  %0 = llvm.invoke @foo(%arg0) to ^bb1 unwind ^bb2 : (i32) -> i32
^bb1:
  %1 = llvm.invoke @foo(%0) to ^bb3 unwind ^bb4 : (i32) -> i32
^bb2:
  %2 = llvm.landingpad cleanup : !llvm.struct<(ptr, i32)>
  llvm.resume %2 : !llvm.struct<(ptr, i32)>
^bb3:
  llvm.return %1 : i32
^bb4:
  %3 = llvm.landingpad cleanup : i32
  llvm.resume %3 : i32
}

// -----

llvm.func @foo(i32) -> i32

llvm.func @caller(%arg0: i32) -> i32 {
  %0 = llvm.mlir.constant(1 : i32) : i32
  %1 = llvm.invoke @foo(%0) to ^bb1 unwind ^bb2 : (i32) -> i32
^bb1: // pred: ^bb0
  llvm.return %0 : i32
^bb2: // pred: ^bb0
  // expected-error@+1 {{llvm.landingpad needs to be in a function with a personality}}
  %2 = llvm.landingpad cleanup : !llvm.struct<(ptr, i32)>
  llvm.resume %2 : !llvm.struct<(ptr, i32)>
}

// -----

func.func @invalid_ordering_in_fence() {
  // expected-error @+1 {{can be given only acquire, release, acq_rel, and seq_cst orderings}}
  llvm.fence syncscope("agent") monotonic
}

// -----

// expected-error @+1 {{invalid data layout descriptor}}
module attributes {llvm.data_layout = "#vjkr32"} {
  func.func @invalid_data_layout()
}

// -----

func.func @switch_superfluous_comma(%arg0 : i64) {
  // expected-error@+3 {{custom op 'llvm.switch' expected integer value}}
  llvm.switch %arg0 : i32, ^bb1 [
    42: ^bb2,
  ]
^bb1:
  llvm.return
^bb2:
  llvm.return
}

// -----

func.func @switch_wrong_number_of_weights(%arg0 : i32) {
  // expected-error@+1 {{expects number of branch weights to match number of successors: 3 vs 2}}
  llvm.switch %arg0 : i32, ^bb1 [
    42: ^bb2(%arg0, %arg0 : i32, i32)
  ] weights([13, 17, 19])

^bb1: // pred: ^bb0
  llvm.return

^bb2(%1: i32, %2: i32): // pred: ^bb0
  llvm.return
}

// -----

func.func @switch_case_type_mismatch(%arg0 : i64) {
  // expected-error@below {{expects case value type to match condition value type}}
  "llvm.switch"(%arg0)[^bb1, ^bb2] <{case_operand_segments = array<i32: 0>, case_values = dense<42> : vector<1xi32>, operandSegmentSizes = array<i32: 1, 0, 0>}> : (i64) -> ()
^bb1: // pred: ^bb0
  llvm.return
^bb2: // pred: ^bb0
  llvm.return
}

// -----

llvm.func @switch_duplicate_case_value(%arg0 : i8) {
  // expected-error@+1 {{'llvm.switch' op case value -1 (unsigned 255) is repeated (cases 0 and 2)}}
  llvm.switch %arg0 : i8, ^bb1 [
    -1: ^bb1,
    1: ^bb1,
    -1: ^bb1
  ]
^bb1:
  llvm.return
}

// -----

// expected-error@below {{expected zero value for 'common' linkage}}
llvm.mlir.global common @non_zero_global_common_linkage(42 : i32) : i32

// -----

// expected-error@below {{expected zero value for 'common' linkage}}
llvm.mlir.global common @non_zero_compound_global_common_linkage(dense<[0, 0, 0, 1, 0]> : vector<5xi32>) : !llvm.array<5 x i32>

// -----

// expected-error@below {{expected array type for 'appending' linkage}}
llvm.mlir.global appending @non_array_type_global_appending_linkage() : i32

// -----

module {
  llvm.func @accessGroups(%arg0 : !llvm.ptr) {
      // expected-error@below {{attribute 'access_groups' failed to satisfy constraint: LLVM dialect access group metadata array}}
      %0 = llvm.load %arg0 <access_groups = [@func1]> : !llvm.ptr -> i32
      llvm.return
  }
  llvm.func @func1() {
    llvm.return
  }
}

// -----

module {
  llvm.func @accessGroups(%arg0 : !llvm.ptr, %arg1 : i32, %arg2 : i32) {
      // expected-error@below {{attribute 'access_groups' failed to satisfy constraint: LLVM dialect access group metadata array}}
      %0 = llvm.cmpxchg %arg0, %arg1, %arg2 acq_rel monotonic <access_groups = ["test"]> : !llvm.ptr, i32
      llvm.return
  }
}

// -----

module {
  llvm.func @aliasScope(%arg0 : !llvm.ptr, %arg1 : i32, %arg2 : i32) {
      // expected-error@below {{attribute 'alias_scopes' failed to satisfy constraint: LLVM dialect alias scope array}}
      %0 = llvm.cmpxchg %arg0, %arg1, %arg2 acq_rel monotonic <alias_scopes = ["test"]> : !llvm.ptr, i32
      llvm.return
  }
}

// -----

module {
  llvm.func @noAliasScopes(%arg0 : !llvm.ptr) {
      // expected-error@below {{attribute 'noalias_scopes' failed to satisfy constraint: LLVM dialect alias scope array}}
      %0 = llvm.load %arg0 <noalias_scopes = ["test"]> : !llvm.ptr -> i32
      llvm.return
  }
}

// -----

llvm.func @wmmaLoadOp_invalid_mem_space(%arg0: !llvm.ptr<5>, %arg1: i32) {
  // expected-error@+1 {{'nvvm.wmma.load' op expected source pointer in memory space 0, 1, 3}}
  %0 = nvvm.wmma.load %arg0, %arg1
    , m = 16, n = 16, k = 16, layout = <row>, element_type = <f16>, fragment = a
    : (!llvm.ptr<5>) -> !llvm.struct<(vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>)>
  llvm.return
}

// -----

llvm.func @wmmaLoadOp_invalid_AOp(%arg0: !llvm.ptr<3>, %arg1: i32) {
  // expected-error@+1 {{'nvvm.wmma.load' op expected destination type is a structure of 8 elements of type 'vector<2xf16>'}}
  %0 = nvvm.wmma.load %arg0, %arg1
  , m = 16, n = 16, k = 16, layout = <row>, element_type = <f16>, fragment = a
  : (!llvm.ptr<3>) -> !llvm.struct<(vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>)>
  llvm.return
}

// -----

llvm.func @wmmaLoadOp_invalid_BOp(%arg0: !llvm.ptr<3>, %arg1: i32) {
  // expected-error@+1 {{'nvvm.wmma.load' op expected destination type is a structure of 8 elements of type 'vector<2xf16>'}}
 %0 = nvvm.wmma.load %arg0, %arg1
 , m = 16, n = 16, k = 16, layout = <row>, element_type = <f16>, fragment = b
 : (!llvm.ptr<3>) -> !llvm.struct<(vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>)>

  llvm.return
}

// -----

llvm.func @wmmaLoadOp_invalid_COp(%arg0: !llvm.ptr<3>, %arg1: i32) {
  // expected-error@+1 {{'nvvm.wmma.load' op expected destination type is a structure of 4 elements of type 'vector<2xf16>'}}
 %0 = nvvm.wmma.load %arg0, %arg1
   , m = 16, n = 16, k = 16, layout = <row>, element_type = <f16>, fragment = c
   : (!llvm.ptr<3>) -> !llvm.struct<(vector<2xf16>, vector<2xf16>)>

  llvm.return
}

// -----

llvm.func @wmmaStoreOp_invalid_mem_space(%arg0: !llvm.ptr<5>, %arg1: i32,
                            %arg2: vector<2 x f16>, %arg3: vector<2 x f16>,
                            %arg4: vector<2 x f16>, %arg5: vector<2 xf16>) {
  // expected-error@+1 {{'nvvm.wmma.store' op expected operands to be a source pointer in memory space 0, 1, 3}}
  nvvm.wmma.store %arg0, %arg1, %arg2, %arg3, %arg4, %arg5
    m = 16, n = 16, k = 16, layout = <row>, element_type = <f16>
    : !llvm.ptr<5>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>
  llvm.return
}

// -----

llvm.func @gpu_wmma_mma_op_invalid_operands(%arg0: vector<2 x f16>, %arg1: vector<2 x f16>,
                        %arg2: vector<2 x f16>, %arg3: vector<2 x f16>,
                        %arg4: vector<2 x f16>, %arg5: vector<2 x f16>,
                        %arg6: vector<2 x f16>, %arg7: vector<2 x f16>,
                        %arg8: vector<2 x f16>, %arg9: vector<2 x f16>,
                        %arg10: vector<2 x f16>, %arg11: vector<2 x f16>,
                        %arg12: vector<2 x f16>, %arg13: vector<2 x f16>,
                        %arg14: vector<2 x f16>, %arg15: vector<2 x f16>,
                        %arg16: vector<2 x f16>, %arg17: vector<2 x f16>,
                        %arg18: vector<2 x f16>) {
  // expected-error@+1 {{'nvvm.wmma.mma' op expected 20 arguments}}
  %0 = nvvm.wmma.mma %arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7, %arg8, %arg9, %arg10, %arg11, %arg12, %arg13, %arg14, %arg15, %arg16, %arg17, %arg18
    m = 16, n = 16, k = 16, layout_a = <row>, layout_b = <row>, element_type_a = <f16>, element_type_b = <f16>
    : (vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>,
       vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>)
      -> !llvm.struct<(vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>)>
  llvm.return
}

// -----

llvm.func @gpu_wmma_mma_op_results(%arg0: vector<2 x f16>, %arg1: vector<2 x f16>,
                        %arg2: vector<2 x f16>, %arg3: vector<2 x f16>,
                        %arg4: vector<2 x f16>, %arg5: vector<2 x f16>,
                        %arg6: vector<2 x f16>, %arg7: vector<2 x f16>,
                        %arg8: vector<2 x f16>, %arg9: vector<2 x f16>,
                        %arg10: vector<2 x f16>, %arg11: vector<2 x f16>,
                        %arg12: vector<2 x f16>, %arg13: vector<2 x f16>,
                        %arg14: vector<2 x f16>, %arg15: vector<2 x f16>,
                        %arg16: vector<2 x f16>, %arg17: vector<2 x f16>,
                        %arg18: vector<2 x f16>, %arg19: vector<2 x f16>) {
  // expected-error@+1 {{'nvvm.wmma.mma' op expected destination type is a structure of 4 elements of type 'vector<2xf16>'}}
  %0 = nvvm.wmma.mma %arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7, %arg8, %arg9, %arg10, %arg11, %arg12, %arg13, %arg14, %arg15, %arg16, %arg17, %arg18, %arg19
    m = 16, n = 16, k = 16, layout_a = <row>, layout_b = <row>, element_type_a = <f16>, element_type_b = <f16>
    : (vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>,
       vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>, vector<2 x f16>)
      -> !llvm.struct<(vector<2 x f16>, vector<2 x f16>, vector<2 x f16>)>  llvm.return
}

// -----

llvm.func @gpu_wmma_mma_op_invalid_ab_operands(%arg0: vector<2 x f16>, %arg1: vector<2 x f16>,
                        %arg2: vector<2 x f16>, %arg3: vector<2 x f16>,
                        %arg4: vector<2 x f16>, %arg5: vector<2 x f16>,
                        %arg6: vector<2 x f16>, %arg7: vector<2 x f16>,
                        %arg8: vector<2 x f16>, %arg9: vector<2 x f16>,
                        %arg10: vector<2 x f16>, %arg11: vector<2 x f16>,
                        %arg12: vector<2 x f16>, %arg13: vector<2 x f16>,
                        %arg14: vector<2 x f16>, %arg15: f32,
                        %arg16: f32, %arg17: f32, %arg18: f32, %arg19: f32,
                        %arg20: f32, %arg21: f32, %arg22: f32, %arg23: f32) {
  // expected-error@+1 {{'nvvm.wmma.mma' op expected argument 15 to be of type 'vector<2xf16>'}}
  %0 = nvvm.wmma.mma %arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7, %arg8, %arg9, %arg10, %arg11, %arg12, %arg13, %arg14, %arg15, %arg16, %arg17, %arg18, %arg19, %arg20, %arg21, %arg22, %arg23
    m = 16, n = 16, k = 16, layout_a = <row>, layout_b = <row>, element_type_a = <f16>, element_type_b = <f32>
    : (vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, f32, f32, f32, f32, f32, f32, f32, f32, f32) -> !llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f32)>
  llvm.return
}

// -----

llvm.func @gpu_wmma_mma_op_invalid_c_operand(%arg0: vector<2 x f16>, %arg1: vector<2 x f16>,
                        %arg2: vector<2 x f16>, %arg3: vector<2 x f16>,
                        %arg4: vector<2 x f16>, %arg5: vector<2 x f16>,
                        %arg6: vector<2 x f16>, %arg7: vector<2 x f16>,
                        %arg8: vector<2 x f16>, %arg9: vector<2 x f16>,
                        %arg10: vector<2 x f16>, %arg11: vector<2 x f16>,
                        %arg12: vector<2 x f16>, %arg13: vector<2 x f16>,
                        %arg14: vector<2 x f16>, %arg15: vector<2xf16>,
                        %arg16: f32, %arg17: f32, %arg18: f32, %arg19: f32,
                        %arg20: f32, %arg21: f32, %arg22: f32, %arg23: vector<2xf16>) {
  // expected-error@+1 {{'nvvm.wmma.mma' op expected argument 23 to be of type 'f32'}}
  %0 = nvvm.wmma.mma %arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7, %arg8, %arg9, %arg10, %arg11, %arg12, %arg13, %arg14, %arg15, %arg16, %arg17, %arg18, %arg19, %arg20, %arg21, %arg22, %arg23
    m = 16, n = 16, k = 16, layout_a = <row>, layout_b = <row>, element_type_a = <f16>, element_type_b = <f32>
    : (vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, f32, f32, f32, f32, f32, f32, f32, vector<2xf16>) -> !llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f32)>
  llvm.return
}

// -----

llvm.func @gpu_wmma_mma_op_invalid_result(%arg0: vector<2 x f16>, %arg1: vector<2 x f16>,
                        %arg2: vector<2 x f16>, %arg3: vector<2 x f16>,
                        %arg4: vector<2 x f16>, %arg5: vector<2 x f16>,
                        %arg6: vector<2 x f16>, %arg7: vector<2 x f16>,
                        %arg8: vector<2 x f16>, %arg9: vector<2 x f16>,
                        %arg10: vector<2 x f16>, %arg11: vector<2 x f16>,
                        %arg12: vector<2 x f16>, %arg13: vector<2 x f16>,
                        %arg14: vector<2 x f16>, %arg15: vector<2xf16>,
                        %arg16: f32, %arg17: f32, %arg18: f32, %arg19: f32,
                        %arg20: f32, %arg21: f32, %arg22: f32, %arg23: f32) {
  // expected-error@+1 {{'nvvm.wmma.mma' op expected destination type is a structure of 8 elements of type 'f32'}}
  %0 = nvvm.wmma.mma %arg0, %arg1, %arg2, %arg3, %arg4, %arg5, %arg6, %arg7, %arg8, %arg9, %arg10, %arg11, %arg12, %arg13, %arg14, %arg15, %arg16, %arg17, %arg18, %arg19, %arg20, %arg21, %arg22, %arg23
    m = 16, n = 16, k = 16, layout_a = <row>, layout_b = <row>, element_type_a = <f16>, element_type_b = <f32>
    : (vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, vector<2xf16>, f32, f32, f32, f32, f32, f32, f32, f32) -> !llvm.struct<(f32, f32, f32, f32, f32, f32, f32, vector<2xf16>)>
  llvm.return
}

// -----

llvm.func @caller() {
  // expected-error @below {{expected function call to produce a value}}
  llvm.call @callee() : () -> ()
  llvm.return
}

llvm.func @callee() -> i32

// -----

llvm.func @caller() {
  // expected-error @below {{calling function with void result must not produce values}}
  %0 = llvm.call @callee() : () -> i32
  llvm.return
}

llvm.func @callee() -> ()

// -----

llvm.func @caller() {
  // expected-error @below {{expected function with 0 or 1 result}}
  %0:2 = llvm.call @callee() : () -> (i32, f32)
  llvm.return
}

llvm.func @callee() -> !llvm.struct<(i32, f32)>

// -----

func.func @bitcast(%arg0: vector<2x3xf32>) {
  // expected-error @below {{op operand #0 must be LLVM-compatible non-aggregate type}}
  llvm.bitcast %arg0 : vector<2x3xf32> to vector<2x3xi32>
  return
}

// -----

func.func @cp_async(%arg0: !llvm.ptr<3>, %arg1: !llvm.ptr<1>) {
  // expected-error @below {{expected byte size to be either 4, 8 or 16.}}
  nvvm.cp.async.shared.global %arg0, %arg1, 32, cache = cg : !llvm.ptr<3>, !llvm.ptr<1>
  return
}

// -----

func.func @cp_async(%arg0: !llvm.ptr<3>, %arg1: !llvm.ptr<1>) {
  // expected-error @below {{CG cache modifier is only support for 16 bytes copy.}}
  nvvm.cp.async.shared.global %arg0, %arg1, 8, cache = cg : !llvm.ptr<3>, !llvm.ptr<1>
  return
}

// -----

func.func @mapa(%a: !llvm.ptr, %b : i32) {
  // expected-error @below {{'nvvm.mapa' op failed to verify that Valid address-space check(or mapping) for mapa Op}}
  %0 = nvvm.mapa %a, %b: !llvm.ptr -> !llvm.ptr<7>
  return
}

// -----

func.func @gep_struct_variable(%arg0: !llvm.ptr, %arg1: i32, %arg2: i32) {
  // expected-error @below {{op expected index 1 indexing a struct to be constant}}
  llvm.getelementptr %arg0[%arg1, %arg1] : (!llvm.ptr, i32, i32) -> !llvm.ptr, !llvm.struct<(i32)>
  return
}

// -----

func.func @gep_out_of_bounds(%ptr: !llvm.ptr, %idx: i64) {
  // expected-error @below {{index 2 indexing a struct is out of bounds}}
  llvm.getelementptr %ptr[%idx, 1, 3] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.struct<(i32, struct<(i32, f32)>)>
  return
}

// -----

func.func @non_splat_shuffle_on_scalable_vector(%arg0: vector<[4]xf32>) {
  // expected-error@below {{expected a splat operation for scalable vectors}}
  %0 = llvm.shufflevector %arg0, %arg0 [0, 0, 0, 1] : vector<[4]xf32>
  return
}

// -----

llvm.mlir.global internal @side_effecting_global() : !llvm.struct<(i8)> {
  %0 = llvm.mlir.constant(1 : i64) : i64
  // expected-error@below {{ops with side effects not allowed in global initializers}}
  %1 = llvm.alloca %0 x !llvm.struct<(i8)> : (i64) -> !llvm.ptr
  %2 = llvm.load %1 : !llvm.ptr -> !llvm.struct<(i8)>
  llvm.return %2 : !llvm.struct<(i8)>
}

// -----

func.func @insert_vector_invalid_source_vector_size(%arg0 : vector<16385xi8>, %arg1 : vector<[16]xi8>) {
  // expected-error@+1 {{op failed to verify that vectors are not bigger than 2^17 bits.}}
  %0 = llvm.intr.vector.insert %arg0, %arg1[0] : vector<16385xi8> into vector<[16]xi8>
}

// -----

func.func @insert_vector_overflowing_source_vector_size(%arg0 : vector<536870913xi8>, %arg1 : vector<16xi8>) {
  // expected-error@+1 {{op failed to verify that vectors are not bigger than 2^17 bits.}}
  %0 = llvm.intr.vector.insert %arg0, %arg1[0] : vector<536870913xi8> into vector<16xi8>
}

// -----

func.func @insert_scalable_vector_truncating_source_vector_size(%arg0 : vector<[4294967296]xi8>, %arg1 : vector<[16]xi8>) {
  // expected-error@+1 {{op failed to verify that vectors are not bigger than 2^17 bits.}}
  %0 = llvm.intr.vector.insert %arg0, %arg1[0] : vector<[4294967296]xi8> into vector<[16]xi8>
}

// -----

func.func @insert_vector_saturating_source_vector_size(%arg0 : vector<2305843009213693953xi8>, %arg1 : vector<16xi8>) {
  // expected-error@+1 {{op failed to verify that vectors are not bigger than 2^17 bits.}}
  %0 = llvm.intr.vector.insert %arg0, %arg1[0] : vector<2305843009213693953xi8> into vector<16xi8>
}

// -----

func.func @insert_vector_invalid_dest_vector_size(%arg0 : vector<16xi8>, %arg1 : vector<[16385]xi8>) {
  // expected-error@+1 {{op failed to verify that vectors are not bigger than 2^17 bits.}}
  %0 = llvm.intr.vector.insert %arg0, %arg1[0] : vector<16xi8> into vector<[16385]xi8>
}

// -----

func.func @insert_scalable_into_fixed_length_vector(%arg0 : vector<[8]xf32>, %arg1 : vector<16xf32>) {
  // expected-error@+1 {{op failed to verify that it is not inserting scalable into fixed-length vectors.}}
  %0 = llvm.intr.vector.insert %arg0, %arg1[0] : vector<[8]xf32> into vector<16xf32>
}

// -----

func.func @extract_vector_invalid_source_vector_size(%arg0 : vector<[16385]xi8>) {
  // expected-error@+1 {{op failed to verify that vectors are not bigger than 2^17 bits.}}
  %0 = llvm.intr.vector.extract %arg0[0] : vector<16xi8> from vector<[16385]xi8>
}

// -----

func.func @extract_vector_overflowing_source_vector_size(%arg0 : vector<536870913xi8>) {
  // expected-error@+1 {{op failed to verify that vectors are not bigger than 2^17 bits.}}
  %0 = llvm.intr.vector.extract %arg0[0] : vector<16xi8> from vector<536870913xi8>
}

// -----

func.func @extract_scalable_vector_truncating_source_vector_size(%arg0 : vector<[4294967296]xi8>) {
  // expected-error@+1 {{op failed to verify that vectors are not bigger than 2^17 bits.}}
  %0 = llvm.intr.vector.extract %arg0[0] : vector<16xi8> from vector<[4294967296]xi8>
}

// -----

func.func @extract_vector_saturating_source_vector_size(%arg0 : vector<2305843009213693953xi8>) {
  // expected-error@+1 {{op failed to verify that vectors are not bigger than 2^17 bits.}}
  %0 = llvm.intr.vector.extract %arg0[0] : vector<16xi8> from vector<2305843009213693953xi8>
}

// -----

func.func @extract_vector_invalid_result_vector_size(%arg0 : vector<[16]xi8>) {
  // expected-error@+1 {{op failed to verify that vectors are not bigger than 2^17 bits.}}
  %0 = llvm.intr.vector.extract %arg0[0] : vector<16385xi8> from vector<[16]xi8>
}

// -----

func.func @extract_scalable_from_fixed_length_vector(%arg0 : vector<16xf32>) {
  // expected-error@+1 {{op failed to verify that it is not extracting scalable from fixed-length vectors.}}
  %0 = llvm.intr.vector.extract %arg0[0] : vector<[8]xf32> from vector<16xf32>
}


// -----

func.func @vector_interleave2_bad_type0(%vec1: vector<[2]xf16>, %vec2 : vector<[4]xf16>) {
  // expected-error@+1 {{op failed to verify that all of {vec1, vec2} have same type}}
  %0 = "llvm.intr.vector.interleave2"(%vec1, %vec2) : (vector<[2]xf16>, vector<[4]xf16>) -> vector<[8]xf16>
  return
}

// -----

func.func @vector_interleave2_bad_type1(%vec1: vector<[2]xf16>, %vec2 : vector<[2]xf16>) {
  // expected-error@+1 {{op failed to verify that result has twice as many elements as 'vec1'}}
  %0 = "llvm.intr.vector.interleave2"(%vec1, %vec2) : (vector<[2]xf16>, vector<[2]xf16>) -> vector<[8]xf16>
  return
}

// -----

/// result vector type is not scalable.

func.func @vector_interleave2_bad_type2(%vec1: vector<[2]xf16>, %vec2 : vector<[2]xf16>) {
  // expected-error@+1 {{op failed to verify that result has twice as many elements as 'vec1'}}
  %0 = "llvm.intr.vector.interleave2"(%vec1, %vec2) : (vector<[2]xf16>, vector<[2]xf16>) -> vector<4xf16>
  return
}

// -----


/// element type doesn't match.

func.func @vector_interleave2_bad_type3(%vec1: vector<[2]xf16>, %vec2 : vector<[2]xf16>) {
  // expected-error@+1 {{op failed to verify that result has twice as many elements as 'vec1'}}
  %0 = "llvm.intr.vector.interleave2"(%vec1, %vec2) : (vector<[2]xf16>, vector<[2]xf16>) -> vector<[4]xf32>
  return
}

// -----

func.func @invalid_bitcast_ptr_to_i64(%arg : !llvm.ptr) {
  // expected-error@+1 {{can only cast pointers from and to pointers}}
  %1 = llvm.bitcast %arg : !llvm.ptr to i64
}

// -----

func.func @invalid_bitcast_i64_to_ptr() {
  %0 = llvm.mlir.constant(2 : i64) : i64
  // expected-error@+1 {{can only cast pointers from and to pointers}}
  %1 = llvm.bitcast %0 : i64 to !llvm.ptr
}

// -----

func.func @invalid_bitcast_vec_to_ptr(%arg : vector<4x!llvm.ptr>) {
  // expected-error@+1 {{cannot cast vector of pointers to pointer}}
  %0 = llvm.bitcast %arg : vector<4x!llvm.ptr> to !llvm.ptr
}

// -----

func.func @invalid_bitcast_ptr_to_vec(%arg : !llvm.ptr) {
  // expected-error@+1 {{cannot cast pointer to vector of pointers}}
  %0 = llvm.bitcast %arg : !llvm.ptr to vector<4x!llvm.ptr>
}

// -----

func.func @invalid_bitcast_addr_cast(%arg : !llvm.ptr<1>) {
  // expected-error@+1 {{cannot cast pointers of different address spaces, use 'llvm.addrspacecast' instead}}
  %0 = llvm.bitcast %arg : !llvm.ptr<1> to !llvm.ptr
}

// -----

func.func @invalid_bitcast_addr_cast_vec(%arg : vector<4x!llvm.ptr<1>>) {
  // expected-error@+1 {{cannot cast pointers of different address spaces, use 'llvm.addrspacecast' instead}}
  %0 = llvm.bitcast %arg : vector<4x!llvm.ptr<1>> to vector<4x!llvm.ptr>
}

// -----

func.func @invalid_target_ext_alloca() {
  %0 = llvm.mlir.constant(1 : i64) : i64
  // expected-error@+1 {{this target extension type cannot be used in alloca}}
  %1 = llvm.alloca %0 x !llvm.target<"no_alloca"> : (i64) -> !llvm.ptr
}

// -----

func.func @invalid_target_ext_load(%arg0 : !llvm.ptr) {
  // expected-error@+1 {{result #0 must be LLVM type with size, but got '!llvm.target<"no_load">'}}
  %0 = llvm.load %arg0 <alignment = 8> : !llvm.ptr -> !llvm.target<"no_load">
}

// -----

func.func @invalid_target_ext_atomic(%arg0 : !llvm.ptr) {
  // expected-error@+1 {{unsupported type '!llvm.target<"spirv.Event">' for atomic access}}
  %0 = llvm.load %arg0 atomic monotonic <alignment = 8> : !llvm.ptr -> !llvm.target<"spirv.Event">
}

// -----

func.func @invalid_target_ext_constant_unsupported() {
  // expected-error@+1 {{target extension type does not support zero-initializer}}
  %0 = llvm.mlir.zero : !llvm.target<"invalid_constant">
  llvm.return
}

// -----

func.func @invalid_target_ext_constant() {
  // expected-error@+1 {{does not support target extension type.}}
  %0 = llvm.mlir.constant(0 : index) : !llvm.target<"spirv.Event">
  llvm.return
}

// -----

llvm.comdat @__llvm_comdat {
  // expected-error@below {{only comdat selector symbols can appear in a comdat region}}
  llvm.return
}

// -----

llvm.mlir.global @not_comdat(0 : i32) : i32
// expected-error@below {{expected comdat symbol}}
llvm.mlir.global @invalid_global_comdat(0 : i32) comdat(@not_comdat) : i32

// -----

// expected-error@below {{expected comdat symbol}}
llvm.func @invalid_func_comdat() comdat(@foo) {
  llvm.return
}

// -----

func.func @invalid_zext_target_size_equal(%arg: i32)  {
  // expected-error@+1 {{integer width of the output type is smaller or equal to the integer width of the input type}}
  %0 = llvm.zext %arg : i32 to i32
}

// -----

func.func @invalid_zext_target_size(%arg: i32)  {
  // expected-error@+1 {{integer width of the output type is smaller or equal to the integer width of the input type}}
  %0 = llvm.zext %arg : i32 to i16
}

// -----

func.func @invalid_zext_target_size_vector(%arg: vector<1xi32>)  {
  // expected-error@+1 {{integer width of the output type is smaller or equal to the integer width of the input type}}
  %0 = llvm.zext %arg : vector<1xi32> to vector<1xi16>
}

// -----

func.func @invalid_zext_target_shape(%arg: vector<1xi32>)  {
  // expected-error@+1 {{input and output vectors are of incompatible shape}}
  %0 = llvm.zext %arg : vector<1xi32> to vector<2xi64>
}

// -----

func.func @invalid_zext_target_type(%arg: i32)  {
  // expected-error@+1 {{input type is an integer but output type is a vector}}
  %0 = llvm.zext %arg : i32 to vector<1xi64>
}

// -----

func.func @invalid_zext_target_type_two(%arg: vector<1xi32>)  {
  // expected-error@+1 {{input type is a vector but output type is an integer}}
  %0 = llvm.zext %arg : vector<1xi32> to i64
}

// -----

llvm.func @non_variadic(%arg: i32)

llvm.func @invalid_var_callee_type(%arg: i32)  {
  // expected-error@below {{expected var_callee_type to be a variadic function type}}
  llvm.call @non_variadic(%arg) vararg(!llvm.func<void (i32)>) : (i32) -> ()
  llvm.return
}

// -----

llvm.func @variadic(%arg: i32, ...)

llvm.func @invalid_var_callee_type_num_parameters(%arg: i32)  {
  // expected-error@below {{expected var_callee_type to have at most 1 parameters}}
  llvm.call @variadic(%arg) vararg(!llvm.func<void (i32, i64, ...)>) : (i32) -> ()
  llvm.return
}

// -----

llvm.func @invalid_var_callee_type_num_parameters_indirect(%callee : !llvm.ptr, %arg: i32)  {
  // expected-error@below {{expected var_callee_type to have at most 1 parameters}}
  llvm.call %callee(%arg) vararg(!llvm.func<void (i32, i64, ...)>) : !llvm.ptr, (i32) -> ()
  llvm.return
}

// -----

llvm.func @variadic(%arg: i32, ...)

llvm.func @invalid_var_callee_type_parameter_type_mismatch(%arg: i32)  {
  // expected-error@below {{var_callee_type parameter type mismatch: 'i64' != 'i32'}}
  llvm.call @variadic(%arg) vararg(!llvm.func<void (i64, ...)>) : (i32) -> ()
  llvm.return
}

// -----

llvm.func @invalid_var_callee_type_parameter_type_mismatch_indirect(%callee : !llvm.ptr, %arg: i32)  {
  // expected-error@below {{var_callee_type parameter type mismatch: 'i64' != 'i32'}}
  llvm.call %callee(%arg) vararg(!llvm.func<void (i64, ...)>) : !llvm.ptr, (i32) -> ()
  llvm.return
}

// -----

llvm.func @variadic(%arg: i32, ...)

llvm.func @invalid_var_callee_type_non_void(%arg: i32)  {
  // expected-error@below {{expected var_callee_type to return void}}
  llvm.call @variadic(%arg) vararg(!llvm.func<i8 (i32, ...)>) : (i32) -> ()
  llvm.return
}

// -----

llvm.func @variadic(%arg: i32, ...) -> i32

llvm.func @invalid_var_callee_type_return_type_mismatch(%arg: i32)  {
  // expected-error@below {{var_callee_type return type mismatch: 'i8' != 'i32'}}
  %0 = llvm.call @variadic(%arg) vararg(!llvm.func<i8 (i32, ...)>) : (i32) -> (i32)
  llvm.return
}

// -----

llvm.func @non_variadic(%arg: i32)
llvm.func @__gxx_personality_v0(...) -> i32

llvm.func @invalid_var_callee_type(%arg: i32) attributes { personality = @__gxx_personality_v0 } {
  // expected-error@below {{expected var_callee_type to be a variadic function type}}
  llvm.invoke @non_variadic(%arg) to ^bb2 unwind ^bb1 vararg(!llvm.func<void (i32)>) : (i32) -> ()
^bb1:
  %lp = llvm.landingpad cleanup : !llvm.struct<(ptr, i32)>
  llvm.return
^bb2:
  llvm.return
}

// -----

llvm.func @variadic(%arg: i32, ...)
llvm.func @__gxx_personality_v0(...) -> i32

llvm.func @invalid_var_callee_type_num_parameters(%arg: i32) attributes { personality = @__gxx_personality_v0 } {
  // expected-error@below {{expected var_callee_type to have at most 1 parameters}}
  llvm.invoke @variadic(%arg) to ^bb2 unwind ^bb1 vararg(!llvm.func<void (i32, i64, ...)>) : (i32) -> ()
^bb1:
  %lp = llvm.landingpad cleanup : !llvm.struct<(ptr, i32)>
  llvm.return
^bb2:
  llvm.return
}

// -----

llvm.func @__gxx_personality_v0(...) -> i32

llvm.func @invalid_var_callee_type_num_parameters_indirect(%callee : !llvm.ptr, %arg: i32) attributes { personality = @__gxx_personality_v0 } {
  // expected-error@below {{expected var_callee_type to have at most 1 parameters}}
  llvm.invoke %callee(%arg) to ^bb2 unwind ^bb1 vararg(!llvm.func<void (i32, i64, ...)>) : !llvm.ptr, (i32) -> ()
^bb1:
  %lp = llvm.landingpad cleanup : !llvm.struct<(ptr, i32)>
  llvm.return
^bb2:
  llvm.return
}

// -----

llvm.func @variadic(%arg: i32, ...)
llvm.func @__gxx_personality_v0(...) -> i32

llvm.func @invalid_var_callee_type_parameter_type_mismatch(%arg: i32) attributes { personality = @__gxx_personality_v0 } {
  // expected-error@below {{var_callee_type parameter type mismatch: 'i64' != 'i32'}}
  llvm.invoke @variadic(%arg) to ^bb2 unwind ^bb1 vararg(!llvm.func<void (i64, ...)>) : (i32) -> ()
^bb1:
  %lp = llvm.landingpad cleanup : !llvm.struct<(ptr, i32)>
  llvm.return
^bb2:
  llvm.return
}

// -----

llvm.func @__gxx_personality_v0(...) -> i32

llvm.func @invalid_var_callee_type_parameter_type_mismatch_indirect(%callee : !llvm.ptr, %arg: i32) attributes { personality = @__gxx_personality_v0 } {
  // expected-error@below {{var_callee_type parameter type mismatch: 'i64' != 'i32'}}
  llvm.invoke %callee(%arg) to ^bb2 unwind ^bb1 vararg(!llvm.func<void (i64, ...)>) : !llvm.ptr, (i32) -> ()
^bb1:
  %lp = llvm.landingpad cleanup : !llvm.struct<(ptr, i32)>
  llvm.return
^bb2:
  llvm.return
}

// -----

llvm.func @variadic(%arg: i32, ...)
llvm.func @__gxx_personality_v0(...) -> i32

llvm.func @invalid_var_callee_type_non_void(%arg: i32) attributes { personality = @__gxx_personality_v0 } {
  // expected-error@below {{expected var_callee_type to return void}}
  llvm.invoke @variadic(%arg) to ^bb2 unwind ^bb1 vararg(!llvm.func<i8 (i32, ...)>) : (i32) -> ()
^bb1:
  %lp = llvm.landingpad cleanup : !llvm.struct<(ptr, i32)>
  llvm.return
^bb2:
  llvm.return
}

// -----

llvm.func @variadic(%arg: i32, ...) -> i32
llvm.func @__gxx_personality_v0(...) -> i32

llvm.func @invalid_var_callee_type_return_type_mismatch(%arg: i32) attributes { personality = @__gxx_personality_v0 } {
  // expected-error@below {{var_callee_type return type mismatch: 'i8' != 'i32'}}
  %0 = llvm.invoke @variadic(%arg) to ^bb2 unwind ^bb1 vararg(!llvm.func<i8 (i32, ...)>) : (i32) -> (i32)
^bb1:
  %lp = llvm.landingpad cleanup : !llvm.struct<(ptr, i32)>
  llvm.return
^bb2:
  llvm.return
}

// -----

llvm.func @variadic(...)

llvm.func @invalid_variadic_call(%arg: i32)  {
  // expected-error@+1 {{missing var_callee_type attribute for vararg call}}
  "llvm.call"(%arg) <{callee = @variadic}> {operandSegmentSizes = array<i32: 1, 0>, op_bundle_sizes = array<i32>} : (i32) -> ()
  llvm.return
}

// -----

llvm.func @variadic(...)

llvm.func @invalid_variadic_call(%arg: i32)  {
  // expected-error@+1 {{missing var_callee_type attribute for vararg call}}
  "llvm.call"(%arg) <{callee = @variadic}> {operandSegmentSizes = array<i32: 1, 0>, op_bundle_sizes = array<i32>} : (i32) -> ()
  llvm.return
}

// -----

llvm.func @foo(%arg: !llvm.ptr) {
  // expected-error@+1 {{type '!llvm.ptr' cannot be indexed (index #1)}}
  %0 = llvm.getelementptr %arg[0, 4] : (!llvm.ptr) -> !llvm.ptr, !llvm.ptr
  llvm.return
}

// -----

// expected-error @below {{no_inline and always_inline attributes are incompatible}}
llvm.func @alwaysinline_noinline() attributes { always_inline, no_inline } {
  llvm.return
}

// -----

// expected-error @below {{'llvm.func' op with optimize_none must also be no_inline}}
llvm.func @optnone_requires_noinline() attributes { optimize_none } {
  llvm.return
}

// -----

llvm.func @foo()
llvm.func @wrong_number_of_bundle_types() {
  %0 = llvm.mlir.constant(0 : i32) : i32
  // expected-error@+1 {{expected 1 types for operand bundle operands for operand bundle #0, but actually got 2}}
  llvm.call @foo() ["tag"(%0 : i32, i32)] : () -> ()
  llvm.return
}

// -----

llvm.func @wrong_number_of_bundle_types_intrin(%arg0: i32) -> i32 {
  %0 = llvm.mlir.constant(0 : i32) : i32
  // expected-error@+1 {{expected 1 types for operand bundle operands for operand bundle #0, but actually got 2}}
  %1 = llvm.call_intrinsic "llvm.riscv.sha256sig0"(%arg0) ["tag"(%0 : i32, i32)] : (i32 {llvm.signext}) -> (i32)
  llvm.return %1 : i32
}

// -----

llvm.func @foo()
llvm.func @wrong_number_of_bundle_tags() {
  %0 = llvm.mlir.constant(0 : i32) : i32
  %1 = llvm.mlir.constant(1 : i32) : i32
  // expected-error@+1 {{expected 2 operand bundle tags, but actually got 1}}
  "llvm.call"(%0, %1) <{ op_bundle_tags = ["tag"] }> {
    callee = @foo,
    operandSegmentSizes = array<i32: 0, 2>,
    op_bundle_sizes = array<i32: 1, 1>
  } : (i32, i32) -> ()
  llvm.return
}

// -----

llvm.mlir.global external @x(42 : i32) : i32

// expected-error@+1 {{expects type to be a valid element type for an LLVM global alias}}
llvm.mlir.alias external @y : !llvm.label {
  %0 = llvm.mlir.addressof @x : !llvm.ptr
  llvm.return %0 : !llvm.ptr
}

// -----

llvm.mlir.global external @x(42 : i32) : i32

// expected-error@+1 {{linkage not supported in aliases, available options}}
llvm.mlir.alias appending @y2 : i32 {
  %0 = llvm.mlir.addressof @x : !llvm.ptr
  llvm.return %0 : !llvm.ptr
}

// -----

// expected-error@+1 {{initializer region must always return a pointer}}
llvm.mlir.alias external @y3 : i32 {
  %c = llvm.mlir.constant(42 : i64) : i64
  llvm.return %c : i64
}

// -----

llvm.mlir.global external @x(42 : i32) : i32

llvm.mlir.alias external @y4 : i32 {
  %0 = llvm.mlir.addressof @x : !llvm.ptr
  // expected-error@+1 {{ops with side effects are not allowed in alias initializers}}
  %2 = llvm.load %0 : !llvm.ptr -> i32
  llvm.return %0 : !llvm.ptr
}

// -----

llvm.mlir.global external @x(42 : i32) : i32

llvm.mlir.alias external @y5 : i32 {
  // expected-error@+1 {{pointer address space must match address space}}
  %0 = llvm.mlir.addressof @x : !llvm.ptr<4>
  llvm.return %0 : !llvm.ptr<4>
}

// -----

// expected-error@+1{{attribute 'function_metadata' failed to satisfy constraint: array of #llvm.func_metadata attributes}}
llvm.func @function_metadata_value() attributes {function_metadata = [#llvm.md_string<"int">]}

// -----

// expected-error@+1{{function_metadata entry name must not be empty}}
llvm.func @empty_function_metadata_name() attributes {function_metadata = [#llvm.func_metadata<"", #llvm.md_node<#llvm.md_string<"x">>>]}

// -----

// expected-error@+1{{reserved function_metadata entry 'dbg' is not supported by the generic carrier}}
llvm.func @reserved_dbg_function_metadata() attributes {function_metadata = [#llvm.func_metadata<"dbg", #llvm.md_node<#llvm.md_string<"x">>>]}

// -----

// expected-error@+1{{reserved function_metadata entry 'prof' is not supported by the generic carrier}}
llvm.func @reserved_prof_function_metadata() attributes {function_metadata = [#llvm.func_metadata<"prof", #llvm.md_node<#llvm.md_string<"unknown">, #llvm.md_string<"sample-pass">>>]}

// -----

// expected-error@+1{{attribute 'nodes' failed to satisfy constraint: array of #llvm.md_node attributes}}
llvm.named_metadata "not_node" [#llvm.md_string<"int">]

// -----

module {
  llvm.func @foo()

  // expected-error@below {{only integer, integer-like dialect attributes, string, and string-array values are currently supported for unknown key '"yolo"'}}
  llvm.module_flags [#llvm.mlir.module_flag<error, "yolo", @foo>]
}

// -----

module {
  // expected-error@below {{expected module flag key 'amdgpu.buffer.oob.mode' to be unique for non-require flags}}
  llvm.module_flags [#rocdl.buffer_oob_mode_flag<any>,
                     #llvm.mlir.module_flag<max, "amdgpu.buffer.oob.mode",
                                            #rocdl.buffer_oob_mode<strict>>]
}

// -----

module {
  // expected-error@below {{'CG Profile' key expects an array of '#llvm.cgprofile_entry'}}
  llvm.module_flags [#llvm.mlir.module_flag<append, "CG Profile", [
    "yo"
  ]>]
}

// -----

module {
  // expected-error@below {{'CG Profile' key expects an array of '#llvm.cgprofile_entry'}}
  llvm.module_flags [#llvm.mlir.module_flag<append, "CG Profile", 3 : i64>]
}

// -----

module {
  // expected-error@below {{'ProfileSummary' key expects a '#llvm.profile_summary' attribute}}
  llvm.module_flags [#llvm.mlir.module_flag<append, "ProfileSummary", 3 : i64>]
}

// -----

llvm.module_flags [#llvm.mlir.module_flag<error, "ProfileSummary",
     // expected-error@below {{expected one of [SampleProfile, InstrProf, CSInstrProf] for LLVM ProfileSummary format kinds, got: YoloFmt}}
     #llvm.profile_summary<format = "YoloFmt", total_count = 263646, max_count = 86427,
     // expected-error@above {{failed to parse ModuleFlagProfileSummaryAttr parameter 'format' which is to be a `ProfileSummaryFormatKind`}}
       max_internal_count = 86427, max_function_count = 4691,
       num_counts = 3712, num_functions = 796,
       is_partial_profile = 0,
       partial_profile_ratio = 0.000000e+00 : f64,
       detailed_summary =
         <cut_off = 10000, min_count = 86427, num_counts = 1>,
         <cut_off = 100000, min_count = 86427, num_counts = 1>
      // expected-error@below {{failed to parse ModuleFlagAttr parameter}}
>>]

// -----

llvm.func @t0() -> !llvm.ptr {
  %0 = llvm.blockaddress <function = @t0, tag = <id = 1>> : !llvm.ptr
  llvm.blocktag <id = 1>
  llvm.br ^bb1
^bb1:
  // expected-error@+1 {{duplicate block tag '1' in the same function}}
  llvm.blocktag <id = 1>
  llvm.return %0 : !llvm.ptr
}

// -----

llvm.func @t1() -> !llvm.ptr {
  // expected-error@+1 {{expects an existing block label target in the referenced function}}
  %0 = llvm.blockaddress <function = @t1, tag = <id = 1>> : !llvm.ptr
  llvm.br ^bb1
^bb1:
  llvm.return %0 : !llvm.ptr
}

// -----

llvm.func @gep_inbounds_flag_usage(%ptr: !llvm.ptr, %idx: i64) {
  // expected-error@+1 {{'inbounds_flag' cannot be used directly}}
  llvm.getelementptr inbounds_flag %ptr[%idx, 0, %idx] : (!llvm.ptr, i64, i64) -> !llvm.ptr, !llvm.struct<(array<10 x f32>)>
  llvm.return
}

// -----

llvm.func @gep_inrange_reversed(%ptr: !llvm.ptr) {
  // expected-error@+1 {{expected 'inrange' end to be larger than start}}
  llvm.getelementptr inrange <i64, 4, -4> %ptr[0] : (!llvm.ptr) -> !llvm.ptr, i8
  llvm.return
}

// -----

llvm.func @gep_inrange_empty(%ptr: !llvm.ptr) {
  // expected-error@+1 {{expected 'inrange' end to be larger than start}}
  llvm.getelementptr inrange <i64, 1, 1> %ptr[0] : (!llvm.ptr) -> !llvm.ptr, i8
  llvm.return
}

// -----

llvm.func @gep_inrange_wrong_width(%ptr: !llvm.ptr) {
  // expected-error@+1 {{'inrange' bitwidth 32 must match the pointer index bitwidth (64) specified in the datalayout}}
  llvm.getelementptr inrange <i32, -4, 4> %ptr[0] : (!llvm.ptr) -> !llvm.ptr, i8
  llvm.return
}

// -----

module attributes {dlti.dl_spec = #dlti.dl_spec<
  #dlti.dl_entry<!llvm.ptr, dense<[32, 32, 64]> : vector<3xi64>>
>} {
  llvm.func @gep_inrange_wrong_width_32(%ptr: !llvm.ptr) {
    // expected-error@+1 {{'inrange' bitwidth 64 must match the pointer index bitwidth (32) specified in the datalayout}}
    llvm.getelementptr inrange <i64, -4, 4> %ptr[0] : (!llvm.ptr) -> !llvm.ptr, i8
    llvm.return
  }
}

// -----

llvm.mlir.global @bad_struct_array_init_size() : !llvm.array<2x!llvm.struct<(i32, f32)>> {
  // expected-error@below {{'llvm.mlir.constant' op array attribute size does not match array type size in dimension 0: 1 vs. 2}}
  %0 = llvm.mlir.constant([[42 : i32, 1.000000e+00 : f32]]) : !llvm.array<2x!llvm.struct<(i32, f32)>>
  llvm.return %0 : !llvm.array<2x!llvm.struct<(i32, f32)>>
}

// -----

llvm.mlir.global @bad_struct_array_init_nesting() : !llvm.array<1x!llvm.array<1x!llvm.array<1x!llvm.struct<(i32)>>>> {
  // expected-error@below {{'llvm.mlir.constant' op nested attribute for sub-array in dimension 1 at index 0 must be a zero, or undef, or array attribute}}
  %0 = llvm.mlir.constant([[1 : i32]]) : !llvm.array<1x!llvm.array<1x!llvm.array<1x!llvm.struct<(i32)>>>>
  llvm.return %0 : !llvm.array<1x!llvm.array<1x!llvm.array<1x!llvm.struct<(i32)>>>>
}

// -----

llvm.mlir.global @bad_struct_array_init_elements() : !llvm.array<1x!llvm.struct<(i32, f32)>> {
  // expected-error@below {{'llvm.mlir.constant' op nested array attribute size for struct element at index 0 must match struct size: 1 vs. 2}}
  %0 = llvm.mlir.constant([[1 : i32]]) : !llvm.array<1x!llvm.struct<(i32, f32)>>
  llvm.return %0 : !llvm.array<1x!llvm.struct<(i32, f32)>>
}

// -----

llvm.mlir.global internal constant @bad_array_attr_simple_type() : !llvm.array<2 x f64> {
  // expected-error@below {{'llvm.mlir.constant' op for array with an array attribute must have a struct element type}}
  %0 = llvm.mlir.constant([2.5, 7.4]) : !llvm.array<2 x f64>
  llvm.return %0 : !llvm.array<2 x f64>
}

// -----

llvm.mlir.global internal constant @bad_ptr_array_attr_leaf() : !llvm.array<2 x ptr> {
  // expected-error@below {{pointer array element at index 0 must be a flat symbol reference, zero, undef, or poison}}
  %0 = llvm.mlir.constant([1 : i32, @s0]) : !llvm.array<2 x ptr>
  llvm.return %0 : !llvm.array<2 x ptr>
}

llvm.mlir.global private constant @s0("a\00") {addr_space = 0 : i32} : !llvm.array<2 x i8>

// -----

llvm.func @inlineAsmMustTail(%arg0: i32, %arg1 : !llvm.ptr) {
  // expected-error@+1 {{op tail call kind 'musttail' is not supported}}
  %8 = llvm.inline_asm tail_call_kind = <musttail> "foo", "=r,=r,r" %arg0 : (i32) -> !llvm.struct<(i8, i8)>
  llvm.return
}

// -----

llvm.func @invalid_xevm_prefetch(%arg0: !llvm.ptr) {
  // expected-error@+1 {{op operand #0 must be LLVM pointer in address space 1 or LLVM pointer in address space 4}}
  xevm.prefetch %arg0 <{cache_control = #xevm.load_cache_control<L1uc_L2uc_L3uc>}> : (!llvm.ptr)
  llvm.return
}

// -----
llvm.func @invalid_xevm_blockload(%arg0: !llvm.ptr<1>) {
  // expected-error@+1 {{op vector size must be 2, 4 or 8 for element type > 8 bits}}
  %0 = xevm.blockload %arg0 : (!llvm.ptr<1>) -> vector<3xi16>
  llvm.return
}

// -----
llvm.func @invalid_xevm_blockstore(%arg0: !llvm.ptr<1>, %arg1: vector<5xi8>) {
  // expected-error@+1 {{op vector size must be 2, 4, 8 or 16 for 8-bit element type}}
  xevm.blockstore %arg0, %arg1 : (!llvm.ptr<1>, vector<5xi8>)
  llvm.return
}

// -----

llvm.func @invalid_xevm_mma(%loaded_c_casted: vector<4xf32>, %loaded_a: vector<8xi16>, %loaded_b_casted: vector<8xi32>) -> vector<8xf32> {
  // expected-error@+1 {{op type of C operand must match result type}}
  %c_result = xevm.mma %loaded_a, %loaded_b_casted, %loaded_c_casted {shape = <m = 8, n = 16, k = 16>, types = <d = f32, a = f16, b = f16, c = f32>} : (vector<8xi16>, vector<8xi32>, vector<4xf32>) -> vector<8xf32>
  llvm.return %c_result : vector<8xf32>
}

// -----

llvm.func @invalid_xevm_matrix_1(%c: !llvm.ptr<1>, %base_width_c: i32, %base_height_c: i32, %base_pitch_c: i32, %x: i32, %y: i32, %c_result_casted: vector<8xi32>) {
  // expected-error@+1 {{op expecting tile_width to be between 1 and 8}}
  xevm.blockstore2d %c, %base_width_c, %base_height_c, %base_pitch_c, %x, %y, %c_result_casted <{elem_size_in_bits=64 : i32, tile_width=16 : i32, tile_height=8 : i32}> : (!llvm.ptr<1>, i32, i32, i32, i32, i32, vector<8xi32>)
  llvm.return
}

// -----

llvm.func @invalid_xevm_matrix_2(%c: !llvm.ptr<1>, %base_width_c: i32, %base_height_c: i32, %base_pitch_c: i32, %x: i32, %y: i32, %c_result_casted: vector<8xi32>) {
  // expected-error@+1 {{op expecting elem_size_in_bits to be 8, 16, 32, or 64}}
  xevm.blockstore2d %c, %base_width_c, %base_height_c, %base_pitch_c, %x, %y, %c_result_casted <{elem_size_in_bits=18 : i32, tile_width=16 : i32, tile_height=8 : i32}> : (!llvm.ptr<1>, i32, i32, i32, i32, i32, vector<8xi32>)
  llvm.return
}

// -----

llvm.func @invalid_xevm_matrix_3(%a: !llvm.ptr<1>, %base_width_a: i32, %base_height_a: i32, %base_pitch_a: i32, %x: i32, %y: i32) -> vector<8xi16> {
  // expected-error@+1 {{op result size of 128 bits does not match the expected size of 208 bits}}
  %loaded_a = xevm.blockload2d %a, %base_width_a, %base_height_a, %base_pitch_a, %x, %y <{elem_size_in_bits=16 : i32, tile_width=26 : i32, tile_height=8 : i32, v_blocks=1 : i32, transpose=false, pack_register=false, cache_control=#xevm.load_cache_control<L1uc_L2uc_L3uc>}> : (!llvm.ptr<1>, i32, i32, i32, i32, i32) -> vector<8xi16>
  llvm.return %loaded_a : vector<8xi16>
}

// -----

llvm.func @invalid_xevm_truncf_1(%arg0: vector<8xf16>) {
  // expected-error@+1 {{op dst should be 64 bits wide to hold 8 value(s) of 8 bits, but it is 8}}
  %0 = xevm.truncf %arg0 { src_etype = f16, dst_etype = bf8 } : (vector<8xf16>) -> i8
  llvm.return
}

// -----

llvm.func @invalid_xevm_truncf_2(%arg0: f16) {
  // expected-error@+1 {{op dst should be 8 bits wide to hold 1 value(s) of 8 bits, but it is 64}}
  %0 = xevm.truncf %arg0 { src_etype = f16, dst_etype = bf8 } : (f16) -> vector<8xi8>
  llvm.return
}

// -----

llvm.func @invalid_xevm_extf_1(%arg0: vector<8xi8>) {
  // expected-error@+1 {{op src should be 8 bits wide to hold 1 value(s) of 8 bits, but it is 64}}
  %0 = xevm.extf %arg0 { src_etype = bf8, dst_etype = f16 } : (vector<8xi8>) -> f16
  llvm.return
}

// -----

llvm.func @invalid_xevm_extf_2(%arg0: i8) {
  // expected-error@+1 {{op src should be 64 bits wide to hold 8 value(s) of 8 bits, but it is 8}}
  %0 = xevm.extf %arg0 { src_etype = bf8, dst_etype = f16 } : (i8) -> vector<8xf16>
  llvm.return
}

// -----

llvm.func @invalid_xevm_bitcast_shuffle_1(%arg0: vector<8xi16>) {
  // expected-error@+1 {{op expected exactly one of src and res to be a vector}}
  %0 = xevm.bitcast_shuffle %arg0 : (vector<8xi16>) -> vector<8xi16>
  llvm.return
}

// -----

// Only a pack and an unpack are supported, a vector to vector repack is not.
llvm.func @invalid_xevm_bitcast_shuffle_repack(%arg0: vector<8xi16>) {
  // expected-error@+1 {{op expected exactly one of src and res to be a vector}}
  %0 = xevm.bitcast_shuffle %arg0 : (vector<8xi16>) -> vector<4xi32>
  llvm.return
}

// -----

// Neither is a plain scalar to scalar bitcast.
llvm.func @invalid_xevm_bitcast_shuffle_scalar(%arg0: i32) {
  // expected-error@+1 {{op expected exactly one of src and res to be a vector}}
  %0 = xevm.bitcast_shuffle %arg0 : (i32) -> i32
  llvm.return
}

// -----

// The op is bit-preserving and only accepts integer types; a producer holding
// floating point data bitcasts it to a same-width integer beforehand.
llvm.func @invalid_xevm_bitcast_shuffle_float_res(%arg0: vector<2xi16>) {
  // expected-error@+1 {{op result #0 must be 8-bit signless integer or}}
  %0 = xevm.bitcast_shuffle %arg0 : (vector<2xi16>) -> f32
  llvm.return
}

// -----

llvm.func @invalid_xevm_bitcast_shuffle_float_elem(%arg0: vector<4xbf16>) {
  // expected-error@+1 {{op operand #0 must be 8-bit signless integer or}}
  %0 = xevm.bitcast_shuffle %arg0 : (vector<4xbf16>) -> i64
  llvm.return
}

// -----

llvm.func @invalid_xevm_bitcast_shuffle_2(%arg0: vector<8xi16>) {
  // expected-error@+1 {{op src and res types must have the same total bit width}}
  %0 = xevm.bitcast_shuffle %arg0 : (vector<8xi16>) -> i64
  llvm.return
}

// -----

// The shuffle operates at byte granularity, sub-byte element types are invalid.
llvm.func @invalid_xevm_bitcast_shuffle_3(%arg0: vector<8xi4>) {
  // expected-error@+1 {{op operand #0 must be 8-bit signless integer or}}
  %0 = xevm.bitcast_shuffle %arg0 : (vector<8xi4>) -> vector<4xi8>
  llvm.return
}

// -----

llvm.func @invalid_xevm_mma_mx(%loaded_c_casted: vector<4xf32>, %loaded_a: vector<8xi16>, %loaded_b_casted: vector<8xi32>, %scale_a: vector<2xi8>, %scale_b: vector<2xi8>) -> vector<8xf32> {
  // expected-error@+1 {{op type of C operand must match result type}}
  %c_result = xevm.mma_mx %loaded_a, %loaded_b_casted, %scale_a, %scale_b, %loaded_c_casted { shape=<m=8, n=16, k=64>,
    types=<d=f32, a=e2m1, b=e2m1, c=f32> } : (vector<8xi16>, vector<8xi32>, vector<2xi8>, vector<2xi8>, vector<4xf32>) -> vector<8xf32>
  llvm.return %c_result : vector<8xf32>
}

// -----

llvm.func external @resolve_foo() -> !llvm.ptr attributes {dso_local}
// expected-error@+1 {{'llvm.mlir.ifunc' op resolver must be a definition}}
llvm.mlir.ifunc external @foo : !llvm.func<void (ptr, i32)>, !llvm.ptr @resolve_foo dso_local

// -----

llvm.mlir.global external @resolve_foo() : !llvm.ptr
// expected-error@+1 {{'llvm.mlir.ifunc' op must have a function resolver}}
llvm.mlir.ifunc external @foo : !llvm.func<void (ptr, i32)>, !llvm.ptr @resolve_foo dso_local

// -----

// expected-error@+1 {{'llvm.mlir.ifunc' op must have a function resolver}}
llvm.mlir.ifunc private @ifunc : !llvm.func<f32 (i64)>, !llvm.ptr @missing_resolver

// -----

llvm.func external @resolve_foo() -> !llvm.ptr
// expected-error@+1 {{'llvm.mlir.ifunc' op 'common' linkage not supported in ifuncs}}
llvm.mlir.ifunc common @foo : !llvm.func<void (ptr, i32)>, !llvm.ptr @resolve_foo dso_local

// -----

llvm.mlir.global external @resolve_foo() : !llvm.ptr
llvm.mlir.alias external @alias_resolver : !llvm.ptr {
  %0 = llvm.mlir.addressof @resolve_foo : !llvm.ptr
  llvm.return %0 : !llvm.ptr
}
// expected-error@+1 {{'llvm.mlir.ifunc' op must have a function resolver}}
llvm.mlir.ifunc external @foo : !llvm.func<void (ptr, i32)>, !llvm.ptr @alias_resolver dso_local

// -----

llvm.func @invalid_sincos_nonhomogeneous_return_type(%f: f32) -> () {
  // expected-error@+1 {{op expected result type to be a homogeneous struct with two elements matching the operand type}}
  llvm.intr.sincos(%f) : (f32) -> !llvm.struct<(f32, f64)>
}

// -----

llvm.func @invalid_sincos_non_struct_return_type(%f: f32) -> () {
  // expected-error@+1 {{op expected result type to be a homogeneous struct with two elements matching the operand type}}
  llvm.intr.sincos(%f) : (f32) -> f32
}

// -----

llvm.func @invalid_sincos_gt_2_element_struct_return_type(%f: f32) -> () {
  // expected-error@+1 {{op expected result type to be a homogeneous struct with two elements matching the operand type}}
  llvm.intr.sincos(%f) : (f32) -> !llvm.struct<(f32, f32, f32)>
}

// -----

llvm.func @invalid_modf_nonhomogeneous_return_type(%f: f32) -> () {
  // expected-error@+1 {{op expected result type to be a homogeneous struct with two elements matching the operand type}}
  llvm.intr.modf(%f) : (f32) -> !llvm.struct<(f32, f64)>
}

// -----

llvm.func @invalid_modf_non_struct_return_type(%f: f32) -> () {
  // expected-error@+1 {{op expected result type to be a homogeneous struct with two elements matching the operand type}}
  llvm.intr.modf(%f) : (f32) -> f32
}

// -----

llvm.func @invalid_modf_gt_2_element_struct_return_type(%f: f32) -> () {
  // expected-error@+1 {{op expected result type to be a homogeneous struct with two elements matching the operand type}}
  llvm.intr.modf(%f) : (f32) -> !llvm.struct<(f32, f32, f32)>
}

// -----

module {
  // expected-error@+1 {{'llvm.blockaddress' op expects an existing block label target in the referenced function}}
  %0 = llvm.blockaddress <function = @missing_func, tag = <id = 1>> : !llvm.ptr
}

// -----

llvm.func @too_narrow_ptr_to_addr(%arg0 : !llvm.ptr) -> () {
  // expected-error@+1 {{'llvm.ptrtoaddr' op bit-width of integer result type 'i32' must match the pointer bitwidth (64) specified in the datalayout}}
  %0 = llvm.ptrtoaddr %arg0 : !llvm.ptr to i32
}

// -----

module attributes { dlti.dl_spec = #dlti.dl_spec<
  #dlti.dl_entry<!llvm.ptr, dense<[32, 32, 64]> : vector<3xi64>>
>} {
  llvm.func @too_narrow_ptr_to_addr(%arg0 : !llvm.ptr) -> () {
    // expected-error@+1 {{'llvm.ptrtoaddr' op bit-width of integer result type 'i64' must match the pointer bitwidth (32) specified in the datalayout}}
    %0 = llvm.ptrtoaddr %arg0 : !llvm.ptr to i64
  }
}

// -----

func.func @nvvm_read_sreg_tid_x_wrong_type() {
  // expected-error@+1 {{'nvvm.read.ptx.sreg.tid.x' op result #0 must be 32-bit signless integer, but got 'i64'}}
  %0 = nvvm.read.ptx.sreg.tid.x : i64
  return
}

// -----

func.func @nvvm_read_sreg_clock64_wrong_type() {
  // expected-error@+1 {{'nvvm.read.ptx.sreg.clock64' op result #0 must be 64-bit signless integer, but got 'i32'}}
  %0 = nvvm.read.ptx.sreg.clock64 : i32
  return
}

// -----

// expected-error@+1{{custom op 'llvm.mlir.alias' invalid value for thread_local}}
llvm.mlir.alias private thread_local(invalid) unnamed_addr @a30 {dso_local} : i32 {
  %0 = llvm.mlir.addressof @g30 : !llvm.ptr
  llvm.return %0 : !llvm.ptr
}

// -----

// expected-error@+1{{expected ')'}}
llvm.mlir.alias private thread_local(localexec, generaldynamic) unnamed_addr @a30 {dso_local} : i32 {
  %0 = llvm.mlir.addressof @g30 : !llvm.ptr
  llvm.return %0 : !llvm.ptr
}

// -----

// expected-error@+1{{custom op 'llvm.mlir.global' invalid value for thread_local}}
llvm.mlir.global internal thread_local(invalid) constant @thread_local(42 : i32) : i32

// -----

// expected-error@+1{{expected ')'}}
llvm.mlir.global internal thread_local(generaldynamic, localexec) constant @thread_local(42 : i32) : i32

// -----

llvm.func @md_addrspacecast_bad_operand() {
  // expected-error@+1{{expected #llvm.md_global_value, #llvm.md_null, or #llvm.md_addrspacecast operand, but got #llvm.md_string<"not a pointer">}}
  %0 = llvm.mlir.metadata_as_value #llvm.md_addrspacecast<#llvm.md_string<"not a pointer">, 0>
  llvm.return
}

// -----

llvm.func @md_addrspacecast_int_operand() {
  // expected-error@+1{{expected #llvm.md_global_value, #llvm.md_null, or #llvm.md_addrspacecast operand, but got #llvm.md_const<42 : i32>}}
  %0 = llvm.mlir.metadata_as_value #llvm.md_addrspacecast<#llvm.md_const<42 : i32>, 0>
  llvm.return
}

// -----

llvm.func @nvvm_duplicate_fp_modifier(%a: f32, %b: f32) {
  // expected-error@+1 {{`ftz` clause can appear at most once in the expansion of the oilist directive}}
  %0 = nvvm.addf %a, %b ftz = true ftz = true : f32
  llvm.return
}

// -----

// expected-error@+1 {{expected '>'}}
#loop_align_typed = #llvm.loop_annotation<align = 32 : i64>

// -----

// expected-error@+2 {{integer value too large}}
// expected-error@+1 {{failed to parse LoopAnnotationAttr parameter 'align' which is to be a `uint32_t`}}
#loop_align_too_large = #llvm.loop_annotation<align = 4294967296>

// -----

llvm.func @rocdl_asyncmark_unknown_stage() {
  // expected-error@+1 {{custom op 'rocdl.asyncmark' expected string or keyword containing one of the following enum values for attribute 'stages' [all, tensor, global_load_async_to_lds, global_load_async_to_lds_mcast, global_store_async_from_lds, buffer_global_load]}}
  rocdl.asyncmark stages = not_a_stage
  llvm.return
}

// -----

llvm.func @rocdl_cluster_load_wrong_width(%ptr : !llvm.ptr<1>, %mask : i32) {
  // expected-error@+1 {{'rocdl.cluster.load.b32' op result #0 must be 32-bit signless integer, but got 'i64'}}
  %0 = rocdl.cluster.load.b32 %ptr, 0, %mask : !llvm.ptr<1> -> i64
  llvm.return
}

// -----

llvm.func @rocdl_cluster_load_pointer_result(%ptr : !llvm.ptr<1>, %mask : i32) {
  // expected-error@+1 {{custom op 'rocdl.cluster.load.b64' invalid kind of type specified: expected builtin.vector, but found '!llvm.ptr'}}
  %0 = rocdl.cluster.load.b64 %ptr, 0, %mask : !llvm.ptr<1> -> !llvm.ptr
  llvm.return
}

// -----

llvm.func @rocdl_cluster_load_float_result(%ptr : !llvm.ptr<1>, %mask : i32) {
  // expected-error@+1 {{custom op 'rocdl.cluster.load.b32' invalid kind of type specified: expected builtin.integer, but found 'f32'}}
  %0 = rocdl.cluster.load.b32 %ptr, 0, %mask : !llvm.ptr<1> -> f32
  llvm.return
}

// -----

llvm.func @rocdl_cluster_load_scalable_vector(%ptr : !llvm.ptr<1>, %mask : i32) {
  // expected-error@+1 {{'rocdl.cluster.load.b128' op result #0 must be fixed-length vector of 32-bit signless integer values of length 4 of ranks 1, but got 'vector<[4]xi32>'}}
  %0 = rocdl.cluster.load.b128 %ptr, 0, %mask : !llvm.ptr<1> -> vector<[4]xi32>
  llvm.return
}

// -----

func.func @rocdl_cluster_load_multidim_vector(%ptr : !llvm.ptr<1>, %mask : i32) {
  // expected-error@+1 {{'rocdl.cluster.load.b64' op result #0 must be fixed-length vector of 32-bit signless integer values of length 2 of ranks 1, but got 'vector<1x2xi32>'}}
  %0 = rocdl.cluster.load.b64 %ptr, 0, %mask : !llvm.ptr<1> -> vector<1x2xi32>
  return
}

// -----

llvm.func @rocdl_raw_ptr_buffer_atomic_fmin_int(%rsrc : !llvm.ptr<8>, %offset : i32, %vdata : i32) {
  // expected-error@+1 {{'rocdl.raw.ptr.buffer.atomic.fmin' op operand #0 must be 32-bit float or 64-bit float, but got 'i32'}}
  %0 = rocdl.raw.ptr.buffer.atomic.fmin %vdata, %rsrc, %offset, %offset, 0 : i32
  llvm.return
}

// -----

llvm.func @rocdl_raw_ptr_buffer_atomic_fadd_int_vector(%rsrc : !llvm.ptr<8>, %offset : i32, %vdata : vector<2xi16>) {
  // expected-error@+1 {{'rocdl.raw.ptr.buffer.atomic.fadd' op operand #0 must be 32-bit float or 64-bit float or fixed-length vector of 16-bit float values of length 2 of ranks 1 or fixed-length vector of bfloat16 type values of length 2 of ranks 1, but got 'vector<2xi16>'}}
  %0 = rocdl.raw.ptr.buffer.atomic.fadd %vdata, %rsrc, %offset, %offset, 0 : vector<2xi16>
  llvm.return
}

// -----

func.func @rocdl_raw_ptr_buffer_atomic_fadd_multidim_vector(%rsrc : !llvm.ptr<8>, %offset : i32, %vdata : vector<1x2xf16>) {
  // expected-error@+1 {{'rocdl.raw.ptr.buffer.atomic.fadd' op operand #0 must be 32-bit float or 64-bit float or fixed-length vector of 16-bit float values of length 2 of ranks 1 or fixed-length vector of bfloat16 type values of length 2 of ranks 1, but got 'vector<1x2xf16>'}}
  %0 = rocdl.raw.ptr.buffer.atomic.fadd %vdata, %rsrc, %offset, %offset, 0 : vector<1x2xf16>
  return
}

// -----

func.func @rocdl_raw_ptr_buffer_atomic_fadd_multidim_bf16_vector(%rsrc : !llvm.ptr<8>, %offset : i32, %vdata : vector<2x1xbf16>) {
  // expected-error@+1 {{'rocdl.raw.ptr.buffer.atomic.fadd' op operand #0 must be 32-bit float or 64-bit float or fixed-length vector of 16-bit float values of length 2 of ranks 1 or fixed-length vector of bfloat16 type values of length 2 of ranks 1, but got 'vector<2x1xbf16>'}}
  %0 = rocdl.raw.ptr.buffer.atomic.fadd %vdata, %rsrc, %offset, %offset, 0 : vector<2x1xbf16>
  return
}

// -----

llvm.func @rocdl_raw_ptr_buffer_atomic_cond_sub_u32_i64(%rsrc : !llvm.ptr<8>, %offset : i32, %vdata : i64) {
  // expected-error@+1 {{'rocdl.raw.ptr.buffer.atomic.cond.sub.u32' op operand #0 must be 32-bit signless integer, but got 'i64'}}
  %0 = rocdl.raw.ptr.buffer.atomic.cond.sub.u32 %vdata, %rsrc, %offset, %offset, 0 : i64
  llvm.return
}

// -----

llvm.func @rocdl_raw_ptr_buffer_atomic_sub_clamp_u32_i64(%rsrc : !llvm.ptr<8>, %offset : i32, %vdata : i64) {
  // expected-error@+1 {{'rocdl.raw.ptr.buffer.atomic.sub.clamp.u32' op operand #0 must be 32-bit signless integer, but got 'i64'}}
  %0 = rocdl.raw.ptr.buffer.atomic.sub.clamp.u32 %vdata, %rsrc, %offset, %offset, 0 : i64
  llvm.return
}

// -----

llvm.func @rocdl_s_getreg_out_of_range() {
  // expected-error@+1 {{'rocdl.s.getreg' op attribute 'hwreg' failed to satisfy constraint: 32-bit signless integer attribute whose minimum value is 0 whose maximum value is 65535}}
  %0 = rocdl.s.getreg 65536 : i32
  llvm.return
}

// -----

llvm.func @rocdl_s_setreg_negative(%value : i32) {
  // expected-error@+1 {{'rocdl.s.setreg' op attribute 'hwreg' failed to satisfy constraint: 32-bit signless integer attribute whose minimum value is 0 whose maximum value is 65535}}
  rocdl.s.setreg -1, %value
  llvm.return
}

// -----

llvm.func @rocdl_s_sendmsg_rtn_unknown_message() {
  // expected-error@+1 {{custom op 'rocdl.s.sendmsg.rtn' expected string or keyword containing one of the following enum values for attribute 'msg' [get_doorbell, get_ddid, get_tma, get_realtime, save_wave, get_tba, get_tba_to_pc, get_se_aid_id, get_cluster_barrier_state, save_wave_has_tdm]}}
  %0 = rocdl.s.sendmsg.rtn interrupt : i32
  llvm.return
}

// -----

llvm.func @rocdl_raw_ptr_buffer_atomic_cmpswap_float(%rsrc : !llvm.ptr<8>, %offset : i32, %vdata : f32) {
  // expected-error@+1 {{'rocdl.raw.ptr.buffer.atomic.cmpswap' op operand #0 must be 32-bit signless integer or 64-bit signless integer, but got 'f32'}}
  %0 = rocdl.raw.ptr.buffer.atomic.cmpswap %vdata, %vdata, %rsrc, %offset, %offset, 0 : f32
  llvm.return
}

// -----

llvm.func @rocdl_raw_ptr_buffer_atomic_add_float(%rsrc : !llvm.ptr<8>, %offset : i32, %vdata : f32) {
  // expected-error@+1 {{'rocdl.raw.ptr.buffer.atomic.add' op operand #0 must be 32-bit signless integer or 64-bit signless integer, but got 'f32'}}
  %0 = rocdl.raw.ptr.buffer.atomic.add %vdata, %rsrc, %offset, %offset, 0 : f32
  llvm.return
}

// -----

llvm.func @rocdl_raw_ptr_buffer_atomic_xor_i16(%rsrc : !llvm.ptr<8>, %offset : i32, %vdata : i16) {
  // expected-error@+1 {{'rocdl.raw.ptr.buffer.atomic.xor' op operand #0 must be 32-bit signless integer or 64-bit signless integer, but got 'i16'}}
  %0 = rocdl.raw.ptr.buffer.atomic.xor %vdata, %rsrc, %offset, %offset, 0 : i16
  llvm.return
}

// -----

llvm.func @rocdl_raw_ptr_buffer_atomic_swap_f64(%rsrc : !llvm.ptr<8>, %offset : i32, %vdata : f64) {
  // expected-error@+1 {{'rocdl.raw.ptr.buffer.atomic.swap' op operand #0 must be 32-bit signless integer or 64-bit signless integer or 32-bit float, but got 'f64'}}
  %0 = rocdl.raw.ptr.buffer.atomic.swap %vdata, %rsrc, %offset, %offset, 0 : f64
  llvm.return
}

// -----

llvm.func @rocdl_raw_ptr_buffer_atomic_fadd_f16(%rsrc : !llvm.ptr<8>, %offset : i32, %vdata : f16) {
  // expected-error@+1 {{'rocdl.raw.ptr.buffer.atomic.fadd' op operand #0 must be 32-bit float or 64-bit float or fixed-length vector of 16-bit float values of length 2 of ranks 1 or fixed-length vector of bfloat16 type values of length 2 of ranks 1, but got 'f16'}}
  %0 = rocdl.raw.ptr.buffer.atomic.fadd %vdata, %rsrc, %offset, %offset, 0 : f16
  llvm.return
}

// -----

llvm.func @rocdl_raw_ptr_buffer_atomic_fmax_vector(%rsrc : !llvm.ptr<8>, %offset : i32, %vdata : vector<2xf16>) {
  // expected-error@+1 {{'rocdl.raw.ptr.buffer.atomic.fmax' op operand #0 must be 32-bit float or 64-bit float, but got 'vector<2xf16>'}}
  %0 = rocdl.raw.ptr.buffer.atomic.fmax %vdata, %rsrc, %offset, %offset, 0 : vector<2xf16>
  llvm.return
}

// -----

llvm.func @rocdl_wmma_tied_ab_mismatch(%a : vector<16xf16>, %b : vector<8xf16>) {
  // expected-error@+1 {{'rocdl.wmma.f16.16x16x16.f16.tied' op failed to verify that all of {a, b} have same type}}
  %0 = rocdl.wmma.f16.16x16x16.f16.tied %a, %b, %a : (vector<16xf16>, vector<8xf16>, vector<16xf16>) -> vector<16xf16>
  llvm.return
}

// -----

llvm.func @rocdl_wmma_tied_c_res_mismatch(%a : vector<16xi16>, %c : vector<8xi16>) {
  // expected-error@+1 {{'rocdl.wmma.bf16.16x16x16.bf16.tied' op failed to verify that all of {c, res} have same type}}
  %0 = rocdl.wmma.bf16.16x16x16.bf16.tied %a, %a, %c : (vector<16xi16>, vector<16xi16>, vector<8xi16>) -> vector<16xi16>
  llvm.return
}

// -----

llvm.func @rocdl_wmma_c_res_mismatch(%a : vector<16xf16>, %c : vector<8xf32>) {
  // expected-error@+1 {{'rocdl.wmma.f32.16x16x16.f16' op failed to verify that all of {c, res} have same type}}
  %0 = rocdl.wmma.f32.16x16x16.f16 %a, %a, %c : (vector<16xf16>, vector<16xf16>, vector<8xf32>) -> vector<4xf32>
  llvm.return
}

// -----

llvm.func @rocdl_wmma_opsel_ab_mismatch(%a : vector<16xf16>, %b : vector<8xf16>) {
  // expected-error@+1 {{'rocdl.wmma.f16.16x16x16.f16' op failed to verify that all of {a, b} have same type}}
  %0 = rocdl.wmma.f16.16x16x16.f16 %a, %b, %a : (vector<16xf16>, vector<8xf16>, vector<16xf16>) -> vector<16xf16>
  llvm.return
}

// -----

llvm.func @rocdl_wmma_iu_ab_mismatch(%a : vector<4xi32>, %b : vector<2xi32>, %c : vector<8xi32>) {
  // expected-error@+1 {{'rocdl.wmma.i32.16x16x16.iu8' op failed to verify that all of {a, b} have same type}}
  %0 = rocdl.wmma.i32.16x16x16.iu8 %a, %b, %c : (vector<4xi32>, vector<2xi32>, vector<8xi32>) -> vector<8xi32>
  llvm.return
}

// -----

llvm.func @rocdl_wmma_modsc_ab_mismatch(%a : vector<16xf16>, %b : vector<8xf16>, %c : vector<8xf32>) {
  // expected-error@+1 {{'rocdl.wmma.f32.16x16x32.f16' op failed to verify that all of {a, b} have same type}}
  %0 = rocdl.wmma.f32.16x16x32.f16 %a, %b, %c, modC = none : (vector<16xf16>, vector<8xf16>, vector<8xf32>) -> vector<8xf32>
  llvm.return
}

// -----

llvm.func @rocdl_wmma_modsc_diff_ab_mismatch(%a : vector<16xbf16>, %b : vector<8xbf16>, %c : vector<8xf32>) {
  // expected-error@+1 {{'rocdl.wmma.bf16f32.16x16x32.bf16' op failed to verify that all of {a, b} have same type}}
  %0 = rocdl.wmma.bf16f32.16x16x32.bf16 %a, %b, %c, modC = none : (vector<16xbf16>, vector<8xbf16>, vector<8xf32>) -> vector<8xbf16>
  llvm.return
}

// -----

llvm.func @rocdl_wmma_modsabclamp_c_res_mismatch(%a : vector<8xi32>, %c : vector<8xi32>) {
  // expected-error@+1 {{'rocdl.wmma.i32.16x16x64.iu8' op failed to verify that all of {c, res} have same type}}
  %0 = rocdl.wmma.i32.16x16x64.iu8 %a, %a, %c : (vector<8xi32>, vector<8xi32>, vector<8xi32>) -> vector<4xi32>
  llvm.return
}

// -----

llvm.func @rocdl_wmma_scale_c_res_mismatch(%a : vector<16xi32>, %c : vector<4xf32>, %s : i32) {
  // expected-error@+1 {{'rocdl.wmma.scale.f32.16x16x128.f8f6f4' op failed to verify that all of {c, res} have same type}}
  %0 = rocdl.wmma.scale.f32.16x16x128.f8f6f4 %a, %a, %c, %s, %s, fmtA = fp8_e4m3, fmtB = fp8_e4m3, modC = none, scaleAType = row0, fmtScaleA = e8, scaleBType = row0, fmtScaleB = e8 : (vector<16xi32>, vector<16xi32>, vector<4xf32>, i32, i32) -> vector<8xf32>
  llvm.return
}

// -----

llvm.func @rocdl_wmma_scale_f4_c_res_mismatch(%a : vector<16xi32>, %b : vector<8xi32>, %c : vector<8xf32>, %s : i32) {
  // expected-error@+1 {{'rocdl.wmma.scale.f32.32x16x128.f4' op failed to verify that all of {c, res} have same type}}
  %0 = rocdl.wmma.scale.f32.32x16x128.f4 %a, %b, %c, %s, %s, modC = none, scaleAType = row0, fmtScaleA = e8, scaleBType = row0, fmtScaleB = e8 : (vector<16xi32>, vector<8xi32>, vector<8xf32>, i32, i32) -> vector<16xf32>
  llvm.return
}

// -----

llvm.func @rocdl_swmmac_c_res_mismatch(%a : vector<8xf16>, %b : vector<16xf16>, %c : vector<8xf32>, %index : i32) {
  // expected-error@+1 {{'rocdl.swmmac.f32.16x16x32.f16' op failed to verify that all of {c, res} have same type}}
  %0 = rocdl.swmmac.f32.16x16x32.f16 %a, %b, %c, %index : (vector<8xf16>, vector<16xf16>, vector<8xf32>, i32) -> vector<4xf32>
  llvm.return
}

// -----

llvm.func @rocdl_swmmac_v1_c_res_mismatch(%a : vector<2xi32>, %b : vector<4xi32>, %c : vector<8xf32>, %index : i32) {
  // expected-error@+1 {{'rocdl.swmmac.f32.16x16x32.fp8.fp8' op failed to verify that all of {c, res} have same type}}
  %0 = rocdl.swmmac.f32.16x16x32.fp8.fp8 %a, %b, %c, %index : (vector<2xi32>, vector<4xi32>, vector<8xf32>, i32) -> vector<4xf32>
  llvm.return
}

// -----

llvm.func @rocdl_swmmac_v1_reuse_c_res_mismatch(%a : vector<8xi32>, %b : vector<16xi32>, %c : vector<8xf32>, %index : i32) {
  // expected-error@+1 {{'rocdl.swmmac.f32.16x16x128.fp8.fp8' op failed to verify that all of {c, res} have same type}}
  %0 = rocdl.swmmac.f32.16x16x128.fp8.fp8 %a, %b, %c, %index : (vector<8xi32>, vector<16xi32>, vector<8xf32>, i32) -> vector<4xf32>
  llvm.return
}

// -----

llvm.func @rocdl_swmmac_iu_c_res_mismatch(%a : vector<2xi32>, %b : vector<4xi32>, %c : vector<8xi32>, %index : i32) {
  // expected-error@+1 {{'rocdl.swmmac.i32.16x16x32.iu8' op failed to verify that all of {c, res} have same type}}
  %0 = rocdl.swmmac.i32.16x16x32.iu8 %a, %b, %c, %index : (vector<2xi32>, vector<4xi32>, vector<8xi32>, i32) -> vector<4xi32>
  llvm.return
}

// -----

llvm.func @rocdl_swmmac_modsab_c_res_mismatch(%a : vector<16xf16>, %b : vector<32xf16>, %c : vector<8xf32>, %index : i32) {
  // expected-error@+1 {{'rocdl.swmmac.f32.16x16x64.f16' op failed to verify that all of {c, res} have same type}}
  %0 = rocdl.swmmac.f32.16x16x64.f16 %a, %b, %c, %index : (vector<16xf16>, vector<32xf16>, vector<8xf32>, i32) -> vector<4xf32>
  llvm.return
}

// -----

llvm.func @rocdl_swmmac_modsabclamp_c_res_mismatch(%a : vector<8xi32>, %b : vector<16xi32>, %c : vector<8xi32>, %index : i32) {
  // expected-error@+1 {{'rocdl.swmmac.i32.16x16x128.iu8' op failed to verify that all of {c, res} have same type}}
  %0 = rocdl.swmmac.i32.16x16x128.iu8 %a, %b, %c, %index : (vector<8xi32>, vector<16xi32>, vector<8xi32>, i32) -> vector<4xi32>
  llvm.return
}

// -----

func.func @rocdl_mfma_multidim_vector(%a : vector<2x2xf16>, %c : vector<4xf32>) {
  // expected-error@+1 {{'rocdl.mfma.f32.16x16x16f16' op operand #0 must be fixed-length vector of 16-bit float values of length 4 of ranks 1, but got 'vector<2x2xf16>'}}
  %0 = rocdl.mfma.f32.16x16x16f16 %a, %a, %c, 0, 0, none : (vector<2x2xf16>, vector<2x2xf16>, vector<4xf32>) -> vector<4xf32>
  return
}

// -----
#tbaa_root = #llvm.tbaa_root<id = "Simple C++ TBAA">
#tbaa_type_desc = #llvm.tbaa_type_desc<id = "omnipotent char", members = {<#tbaa_root, 0>}>
#tbaa_type_desc1 = #llvm.tbaa_type_desc<id = "int", members = {<#tbaa_type_desc, 0>}>
#tbaa_tag = #llvm.tbaa_tag<base_type = #tbaa_type_desc1, access_type = #tbaa_type_desc1, offset = 0>
llvm.func @tbaa_struct_equal_offsets(%arg0: !llvm.ptr, %arg1: !llvm.ptr) {
  %0 = llvm.mlir.constant(12 : i64) : i64
  // Equal offsets are allowed: the rule is non-decreasing, not increasing.
  "llvm.intr.memcpy"(%arg0, %arg1, %0) <{isVolatile = false, tbaa_struct = [#llvm.tbaa_struct_field<offset = 8, size = 4, tag = #tbaa_tag>, #llvm.tbaa_struct_field<offset = 8, size = 4, tag = #tbaa_tag>]}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
  llvm.return
}

// -----

#tbaa_root = #llvm.tbaa_root<id = "Simple C++ TBAA">
#tbaa_type_desc = #llvm.tbaa_type_desc<id = "omnipotent char", members = {<#tbaa_root, 0>}>
#tbaa_type_desc1 = #llvm.tbaa_type_desc<id = "int", members = {<#tbaa_type_desc, 0>}>
#tbaa_tag = #llvm.tbaa_tag<base_type = #tbaa_type_desc1, access_type = #tbaa_type_desc1, offset = 0>
llvm.func @tbaa_struct_decreasing_memcpy(%arg0: !llvm.ptr, %arg1: !llvm.ptr) {
  %0 = llvm.mlir.constant(12 : i64) : i64
  // expected-error@+1 {{tbaa.struct field offsets must be non-decreasing}}
  "llvm.intr.memcpy"(%arg0, %arg1, %0) <{isVolatile = false, tbaa_struct = [#llvm.tbaa_struct_field<offset = 8, size = 4, tag = #tbaa_tag>, #llvm.tbaa_struct_field<offset = 0, size = 4, tag = #tbaa_tag>]}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
  llvm.return
}

// -----

#tbaa_root = #llvm.tbaa_root<id = "Simple C++ TBAA">
#tbaa_type_desc = #llvm.tbaa_type_desc<id = "omnipotent char", members = {<#tbaa_root, 0>}>
#tbaa_type_desc1 = #llvm.tbaa_type_desc<id = "int", members = {<#tbaa_type_desc, 0>}>
#tbaa_tag = #llvm.tbaa_tag<base_type = #tbaa_type_desc1, access_type = #tbaa_type_desc1, offset = 0>
llvm.func @tbaa_struct_decreasing_memmove(%arg0: !llvm.ptr, %arg1: !llvm.ptr) {
  %0 = llvm.mlir.constant(12 : i64) : i64
  // expected-error@+1 {{tbaa.struct field offsets must be non-decreasing}}
  "llvm.intr.memmove"(%arg0, %arg1, %0) <{isVolatile = false, tbaa_struct = [#llvm.tbaa_struct_field<offset = 8, size = 4, tag = #tbaa_tag>, #llvm.tbaa_struct_field<offset = 0, size = 4, tag = #tbaa_tag>]}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
  llvm.return
}

// -----

#tbaa_root = #llvm.tbaa_root<id = "Simple C++ TBAA">
#tbaa_type_desc = #llvm.tbaa_type_desc<id = "omnipotent char", members = {<#tbaa_root, 0>}>
#tbaa_type_desc1 = #llvm.tbaa_type_desc<id = "int", members = {<#tbaa_type_desc, 0>}>
#tbaa_tag = #llvm.tbaa_tag<base_type = #tbaa_type_desc1, access_type = #tbaa_type_desc1, offset = 0>
llvm.func @tbaa_struct_decreasing_memcpy_inline(%arg0: !llvm.ptr, %arg1: !llvm.ptr) {
  %len = llvm.mlir.constant(12 : i64) : i64
  // expected-error@+1 {{tbaa.struct field offsets must be non-decreasing}}
  "llvm.intr.memcpy.inline"(%arg0, %arg1, %len) <{isVolatile = false, tbaa_struct = [#llvm.tbaa_struct_field<offset = 8, size = 4, tag = #tbaa_tag>, #llvm.tbaa_struct_field<offset = 0, size = 4, tag = #tbaa_tag>]}> : (!llvm.ptr, !llvm.ptr, i64) -> ()
  llvm.return
}

// -----

llvm.func @rocdl_math_type_mismatch(%x: f32) {
  // expected-error@+1 {{all of {arg, res} have same type}}
  %0 = rocdl.tanh %x f32 -> f16
  llvm.return
}


// -----

llvm.func @rocdl_math_type_mismatch(%x: f32) {
  // expected-error@+1 {{all of {arg, res} have same type}}
  %0 = rocdl.sin %x f32 -> f16
  llvm.return
}

// -----

llvm.func @rocdl_math_type_mismatch(%x: f32) {
  // expected-error@+1 {{all of {arg, res} have same type}}
  %0 = rocdl.cos %x f32 -> f16
  llvm.return
}

// -----

llvm.func @rocdl_math_type_mismatch(%x: f32) {
  // expected-error@+1 {{all of {arg, res} have same type}}
  %0 = rocdl.rcp %x f32 -> f16
  llvm.return
}

// -----

llvm.func @rocdl_math_type_mismatch(%x: f32) {
  // expected-error@+1 {{all of {arg, res} have same type}}
  %0 = rocdl.exp %x f32 -> f16
  llvm.return
}

// -----

llvm.func @rocdl_math_type_mismatch(%x: f32) {
  // expected-error@+1 {{all of {arg, res} have same type}}
  %0 = rocdl.exp2 %x f32 -> f16
  llvm.return
}

// -----

llvm.func @rocdl_math_type_mismatch(%x: f32) {
  // expected-error@+1 {{all of {arg, res} have same type}}
  %0 = rocdl.log %x f32 -> f16
  llvm.return
}

// -----

llvm.func @rocdl_math_type_mismatch(%x: f32) {
  // expected-error@+1 {{all of {arg, res} have same type}}
  %0 = rocdl.sqrt %x f32 -> f16
  llvm.return
}

// -----

llvm.func @rocdl_math_type_mismatch(%x: f32) {
  // expected-error@+1 {{all of {arg, res} have same type}}
  %0 = rocdl.rsq %x f32 -> f16
  llvm.return
}

// -----

llvm.func @matrix_multiply_invalid_lhs_shape(%lhs: vector<5xi32>, %rhs: vector<12xi32>) -> vector<8xi32> {
  // expected-error@+1 {{op expected LHS to have 6 elements to hold a 2x3 matrix, but got 5}}
  %0 = llvm.intr.matrix.multiply %lhs, %rhs,
    lhs_rows = 2, lhs_columns = 3, rhs_columns = 4 :
    (vector<5xi32>, vector<12xi32>) -> vector<8xi32>
  llvm.return %0 : vector<8xi32>
}

// -----

llvm.func @matrix_multiply_invalid_rhs_shape(%lhs: vector<6xi32>, %rhs: vector<11xi32>) -> vector<8xi32> {
  // expected-error@+1 {{op expected RHS to have 12 elements to hold a 3x4 matrix, but got 11}}
  %0 = llvm.intr.matrix.multiply %lhs, %rhs,
    lhs_rows = 2, lhs_columns = 3, rhs_columns = 4 :
    (vector<6xi32>, vector<11xi32>) -> vector<8xi32>
  llvm.return %0 : vector<8xi32>
}

// -----

llvm.func @matrix_multiply_invalid_result_shape(%lhs: vector<6xi32>, %rhs: vector<12xi32>) -> vector<7xi32> {
  // expected-error@+1 {{op expected result to have 8 elements to hold a 2x4 matrix, but got 7}}
  %0 = llvm.intr.matrix.multiply %lhs, %rhs,
    lhs_rows = 2, lhs_columns = 3, rhs_columns = 4 :
    (vector<6xi32>, vector<12xi32>) -> vector<7xi32>
  llvm.return %0 : vector<7xi32>
}

// -----

llvm.func @matrix_multiply_scalable(%lhs: vector<[6]xi32>, %rhs: vector<12xi32>) -> vector<8xi32> {
  // expected-error@+1 {{op operand #0 must be LLVM dialect-compatible fixed-length vector type, but got 'vector<[6]xi32>'}}
  %0 = llvm.intr.matrix.multiply %lhs, %rhs,
    lhs_rows = 2, lhs_columns = 3, rhs_columns = 4 :
    (vector<[6]xi32>, vector<12xi32>) -> vector<8xi32>
  llvm.return %0 : vector<8xi32>
}

// -----

llvm.func @matrix_transpose_invalid_operand_shape(%m: vector<10xf32>) -> vector<48xf32> {
  // expected-error@+1 {{op expected matrix operand to have 48 elements to hold a 3x16 matrix, but got 10}}
  %0 = llvm.intr.matrix.transpose %m, rows = 3, columns = 16 :
    vector<10xf32> into vector<48xf32>
  llvm.return %0 : vector<48xf32>
}

// -----

llvm.func @matrix_transpose_invalid_result_shape(%m: vector<48xf32>) -> vector<40xf32> {
  // expected-error@+1 {{op expected result to have 48 elements to hold a 16x3 matrix, but got 40}}
  %0 = llvm.intr.matrix.transpose %m, rows = 3, columns = 16 :
    vector<48xf32> into vector<40xf32>
  llvm.return %0 : vector<40xf32>
}

// -----

llvm.func @matrix_transpose_scalable(%m: vector<[48]xf32>) -> vector<48xf32> {
  // expected-error@+1 {{op operand #0 must be LLVM dialect-compatible fixed-length vector type, but got 'vector<[48]xf32>'}}
  %0 = llvm.intr.matrix.transpose %m, rows = 3, columns = 16 :
    vector<[48]xf32> into vector<48xf32>
  llvm.return %0 : vector<48xf32>
}

// -----

llvm.func @matrix_column_major_load_invalid_result_shape(%ptr: !llvm.ptr, %stride: i64) -> vector<40xf32> {
  // expected-error@+1 {{op expected result to have 48 elements to hold a 3x16 matrix, but got 40}}
  %0 = llvm.intr.matrix.column.major.load %ptr, <stride=%stride>,
    is_volatile = false, rows = 3, columns = 16 :
    vector<40xf32> from !llvm.ptr stride i64
  llvm.return %0 : vector<40xf32>
}

// -----

llvm.func @matrix_column_major_load_invalid_stride(%ptr: !llvm.ptr, %stride: i128) -> vector<48xf32> {
  // expected-error@+1 {{op expected stride to have a bitwidth of at most 64, but got 128}}
  %0 = llvm.intr.matrix.column.major.load %ptr, <stride=%stride>,
    is_volatile = false, rows = 3, columns = 16 :
    vector<48xf32> from !llvm.ptr stride i128
  llvm.return %0 : vector<48xf32>
}

// -----

llvm.func @matrix_column_major_store_invalid_matrix_shape(%m: vector<40xf32>, %ptr: !llvm.ptr, %stride: i64) {
  // expected-error@+1 {{op expected matrix operand to have 48 elements to hold a 3x16 matrix, but got 40}}
  llvm.intr.matrix.column.major.store %m, %ptr, <stride=%stride>,
    is_volatile = false, rows = 3, columns = 16 :
    vector<40xf32> to !llvm.ptr stride i64
  llvm.return
}

// -----

llvm.func @matrix_column_major_store_invalid_stride(%m: vector<48xf32>, %ptr: !llvm.ptr, %stride: i128) {
  // expected-error@+1 {{op expected stride to have a bitwidth of at most 64, but got 128}}
  llvm.intr.matrix.column.major.store %m, %ptr, <stride=%stride>,
    is_volatile = false, rows = 3, columns = 16 :
    vector<48xf32> to !llvm.ptr stride i128
  llvm.return
}

// -----

module {
  // expected-error@below {{integer module flag value for key '"unsigned"' must have a signless integer type}}
  llvm.module_flags [#llvm.mlir.module_flag<error, "unsigned", 4 : ui32>]
}

// -----

module {
  // expected-error@below {{integer module flag value for key '"index"' must have a signless integer type}}
  llvm.module_flags [#llvm.mlir.module_flag<error, "index", 4 : index>]
}

// -----

llvm.func @invalid_cvt_f32_bf8(%a0: i32) -> f64 {
  // expected-error@+1 {{'rocdl.cvt.f32.bf8' op result #0 must be 32-bit float}}
  %0 = "rocdl.cvt.f32.bf8"(%a0) <{byteSel = 0 : i32}> : (i32) -> f64
  llvm.return %0 : f64
}

// -----

llvm.func @invalid_cvt_pk_bf8_f32(%a0: f32, %a1: f32, %a2: i32) -> i64 {
  // expected-error@+1 {{'rocdl.cvt.pk.bf8.f32' op result #0 must be 32-bit signless integer}}
  %0 = "rocdl.cvt.pk.bf8.f32"(%a0, %a1, %a2) <{wordSel = false}> : (f32, f32, i32) -> i64
  llvm.return %0 : i64
}

// -----

llvm.func @invalid_cvt_sr_bf8_f32(%a0: f32, %a1: i32, %a2: i32) -> i64 {
  // expected-error@+1 {{'rocdl.cvt.sr.bf8.f32' op result #0 must be 32-bit signless integer}}
  %0 = "rocdl.cvt.sr.bf8.f32"(%a0, %a1, %a2) <{byteSel = 0 : i32}> : (f32, i32, i32) -> i64
  llvm.return %0 : i64
}

// -----

llvm.func @invalid_cvt_f32_fp8(%a0: i32) -> f64 {
  // expected-error@+1 {{'rocdl.cvt.f32.fp8' op result #0 must be 32-bit float}}
  %0 = "rocdl.cvt.f32.fp8"(%a0) <{byteSel = 0 : i32}> : (i32) -> f64
  llvm.return %0 : f64
}

// -----

llvm.func @invalid_cvt_pk_fp8_f32(%a0: f32, %a1: f32, %a2: i32) -> i64 {
  // expected-error@+1 {{'rocdl.cvt.pk.fp8.f32' op result #0 must be 32-bit signless integer}}
  %0 = "rocdl.cvt.pk.fp8.f32"(%a0, %a1, %a2) <{wordSel = false}> : (f32, f32, i32) -> i64
  llvm.return %0 : i64
}

// -----

llvm.func @invalid_cvt_sr_fp8_f32(%a0: f32, %a1: i32, %a2: i32) -> i64 {
  // expected-error@+1 {{'rocdl.cvt.sr.fp8.f32' op result #0 must be 32-bit signless integer}}
  %0 = "rocdl.cvt.sr.fp8.f32"(%a0, %a1, %a2) <{byteSel = 0 : i32}> : (f32, i32, i32) -> i64
  llvm.return %0 : i64
}
