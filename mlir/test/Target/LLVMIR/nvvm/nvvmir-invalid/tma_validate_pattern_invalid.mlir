// RUN: mlir-translate -verify-diagnostics -split-input-file -mlir-to-llvmir %s

// -----

// Every enabled pattern with a predicate on a valid cluster TILE copy.
llvm.func @predicate_reporting_80000000(%dest: !llvm.ptr<7>, %tma: !llvm.ptr, %bar: !llvm.ptr<3>, %c0: i32, %p: i1) {
  // expected-error @below {{data-validity reporting is not supported with predicate}}
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%c0] validate_pattern = per_16bytes_80000000 predicate = %p : !llvm.ptr<7>, !llvm.ptr
  llvm.return
}

// -----

llvm.func @predicate_reporting_8000(%dest: !llvm.ptr<7>, %tma: !llvm.ptr, %bar: !llvm.ptr<3>, %c0: i32, %p: i1) {
  // expected-error @below {{data-validity reporting is not supported with predicate}}
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%c0] validate_pattern = per_16bytes_8000 predicate = %p mode = tile : !llvm.ptr<7>, !llvm.ptr
  llvm.return
}

// -----

// Constant predicates are not special-cased.
llvm.func @predicate_reporting_const_true_80(%dest: !llvm.ptr<7>, %tma: !llvm.ptr, %bar: !llvm.ptr<3>, %c0: i32) {
  %true = llvm.mlir.constant(true) : i1
  // expected-error @below {{data-validity reporting is not supported with predicate}}
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%c0] validate_pattern = per_16bytes_80 predicate = %true : !llvm.ptr<7>, !llvm.ptr
  llvm.return
}

// -----

llvm.func @predicate_reporting_8(%dest: !llvm.ptr<7>, %tma: !llvm.ptr, %bar: !llvm.ptr<3>, %c0: i32, %p: i1) {
  // expected-error @below {{data-validity reporting is not supported with predicate}}
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%c0] validate_pattern = per_16bytes_8 predicate = %p : !llvm.ptr<7>, !llvm.ptr
  llvm.return
}

// -----

llvm.func @predicate_reporting_const_false_ff(%dest: !llvm.ptr<7>, %tma: !llvm.ptr, %bar: !llvm.ptr<3>, %c0: i32) {
  %false = llvm.mlir.constant(false) : i1
  // expected-error @below {{data-validity reporting is not supported with predicate}}
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%c0] validate_pattern = per_element_ff predicate = %false : !llvm.ptr<7>, !llvm.ptr
  llvm.return
}

// -----

// An enabled pattern with a predicate and valid IM2COL offsets.
llvm.func @predicate_reporting_im2col_valid(%dest: !llvm.ptr<7>, %tma: !llvm.ptr, %bar: !llvm.ptr<3>, %c0: i32, %c1: i32, %c2: i32, %off0: i16, %p: i1) {
  // expected-error @below {{data-validity reporting is not supported with predicate}}
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%c0, %c1, %c2] im2col[%off0] validate_pattern = per_16bytes_8000 predicate = %p mode = im2col : !llvm.ptr<7>, !llvm.ptr
  llvm.return
}

// -----

// Unknown enum spelling in custom op syntax.
llvm.func @invalid_custom_pattern_spelling(%dest: !llvm.ptr<7>, %tma: !llvm.ptr, %bar: !llvm.ptr<3>, %c0: i32) {
  // expected-error @below {{expected string or keyword containing one of the following enum values for attribute 'validatePattern' [none, per_16bytes_80000000, per_16bytes_8000, per_16bytes_80, per_16bytes_8, per_element_ff]}}
  nvvm.cp.async.bulk.tensor.shared.cluster.global %dest, %tma, %bar, box[%c0] validate_pattern = bogus : !llvm.ptr<7>, !llvm.ptr
  llvm.return
}

// -----

// Wrong attribute type in the generic non-tensor operation.
llvm.func @wrong_type_bulk(%dst: !llvm.ptr<7>, %src: !llvm.ptr<1>, %bar: !llvm.ptr<3>, %size: i32) {
  // expected-error @below {{Invalid attribute `validatePattern` in property conversion}}
  "nvvm.cp.async.bulk.shared.cluster.global"(%dst, %src, %bar, %size) <{operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 0>, validatePattern = 6 : i32}> : (!llvm.ptr<7>, !llvm.ptr<1>, !llvm.ptr<3>, i32) -> ()
  llvm.return
}

// -----

// Wrong attribute type in the generic tensor operation.
llvm.func @wrong_type_tensor(%dst: !llvm.ptr<7>, %desc: !llvm.ptr, %x: i32, %bar: !llvm.ptr<3>) {
  // expected-error @below {{Invalid attribute `validatePattern` in property conversion}}
  "nvvm.cp.async.bulk.tensor.shared.cluster.global"(%dst, %desc, %x, %bar) <{operandSegmentSizes = array<i32: 1, 1, 1, 1, 0, 0, 0, 0>, mode = #nvvm.tma_load_mode<tile>, isCTAOnly = false, validatePattern = 6 : i32}> : (!llvm.ptr<7>, !llvm.ptr, i32, !llvm.ptr<3>) -> ()
  llvm.return
}
