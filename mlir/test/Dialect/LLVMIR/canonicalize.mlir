// RUN: mlir-opt --pass-pipeline='builtin.module(llvm.func(canonicalize{test-convergence}))' %s -split-input-file | FileCheck %s

// CHECK-LABEL: @fold_icmp_eq
llvm.func @fold_icmp_eq(%arg0 : i32) -> i1 {
  // CHECK: %[[C0:.*]] = llvm.mlir.constant(true) : i1
  %0 = llvm.icmp "eq" %arg0, %arg0 : i32
  // CHECK: llvm.return %[[C0]]
  llvm.return %0 : i1
}

// -----

// CHECK-LABEL: @fold_icmp_ne
llvm.func @fold_icmp_ne(%arg0 : vector<2xi32>) -> vector<2xi1> {
  // CHECK: %[[C0:.*]] = llvm.mlir.constant(dense<false> : vector<2xi1>) : vector<2xi1>
  %0 = llvm.icmp "ne" %arg0, %arg0 : vector<2xi32>
  // CHECK: llvm.return %[[C0]]
  llvm.return %0 : vector<2xi1>
}

// -----

// CHECK-LABEL: @fold_icmp_alloca
llvm.func @fold_icmp_alloca() -> i1 {
  // CHECK: %[[C0:.*]] = llvm.mlir.constant(true) : i1
  %c0 = llvm.mlir.zero : !llvm.ptr
  %c1 = arith.constant 1 : i64
  %0 = llvm.alloca %c1 x i32 : (i64) -> !llvm.ptr
  %1 = llvm.icmp "ne" %c0, %0 : !llvm.ptr
  // CHECK: llvm.return %[[C0]]
  llvm.return %1 : i1
}

// -----

// CHECK-LABEL: @canonicalize_constant_array_alloca
llvm.func @canonicalize_constant_array_alloca() -> !llvm.ptr {
  // CHECK-NEXT: %[[ONE:.*]] = llvm.mlir.constant(1 : i32) : i32
  // CHECK-NEXT: %[[ALLOCA:.*]] = llvm.alloca inalloca %[[ONE]] x !llvm.array<4 x i32> {tag = "preserved", alignment = 16 : i64} : (i32) -> !llvm.ptr
  %c4 = arith.constant 4 : i64
  %alloca = llvm.alloca inalloca %c4 x i32 {alignment = 16 : i64, tag = "preserved"} : (i64) -> !llvm.ptr
  // CHECK-NEXT: llvm.return %[[ALLOCA]] : !llvm.ptr
  llvm.return %alloca : !llvm.ptr
}

// -----

// CHECK-LABEL: @canonicalize_nested_array_alloca
llvm.func @canonicalize_nested_array_alloca() -> !llvm.ptr {
  // CHECK-NEXT: %[[ONE:.*]] = llvm.mlir.constant(1 : i32) : i32
  // CHECK-NEXT: %[[ALLOCA:.*]] = llvm.alloca %[[ONE]] x !llvm.array<4 x array<2 x i32>> : (i32) -> !llvm.ptr
  %c4 = arith.constant 4 : i64
  %alloca = llvm.alloca %c4 x !llvm.array<2 x i32> : (i64) -> !llvm.ptr
  // CHECK-NEXT: llvm.return %[[ALLOCA]] : !llvm.ptr
  llvm.return %alloca : !llvm.ptr
}

// -----

// CHECK-LABEL: @canonicalize_zero_array_alloca
llvm.func @canonicalize_zero_array_alloca() -> !llvm.ptr {
  // CHECK-NEXT: %[[ONE:.*]] = llvm.mlir.constant(1 : i32) : i32
  // CHECK-NEXT: %[[ALLOCA:.*]] = llvm.alloca %[[ONE]] x !llvm.array<0 x i8> : (i32) -> !llvm.ptr
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %alloca = llvm.alloca %c0 x i8 : (i32) -> !llvm.ptr
  // CHECK-NEXT: llvm.return %[[ALLOCA]] : !llvm.ptr
  llvm.return %alloca : !llvm.ptr
}

// -----

// CHECK-LABEL: @do_not_canonicalize_scalar_alloca
llvm.func @do_not_canonicalize_scalar_alloca() -> !llvm.ptr {
  // CHECK-NEXT: %[[ONE:.*]] = arith.constant 1 : i64
  // CHECK-NEXT: %[[ALLOCA:.*]] = llvm.alloca %[[ONE]] x i32 : (i64) -> !llvm.ptr
  %c1 = arith.constant 1 : i64
  %alloca = llvm.alloca %c1 x i32 : (i64) -> !llvm.ptr
  // CHECK-NEXT: llvm.return %[[ALLOCA]] : !llvm.ptr
  llvm.return %alloca : !llvm.ptr
}

// -----

// CHECK-LABEL: @do_not_canonicalize_dynamic_array_alloca
// CHECK-SAME: (%[[SIZE:.*]]: i64)
llvm.func @do_not_canonicalize_dynamic_array_alloca(%size : i64) -> !llvm.ptr {
  // CHECK-NEXT: %[[ALLOCA:.*]] = llvm.alloca %[[SIZE]] x i32 : (i64) -> !llvm.ptr
  %alloca = llvm.alloca %size x i32 : (i64) -> !llvm.ptr
  // CHECK-NEXT: llvm.return %[[ALLOCA]] : !llvm.ptr
  llvm.return %alloca : !llvm.ptr
}

// -----

// CHECK-LABEL: @do_not_canonicalize_large_array_size
llvm.func @do_not_canonicalize_large_array_size() -> !llvm.ptr {
  // CHECK-NEXT: %[[SIZE:.*]] = llvm.mlir.constant(18446744073709551616 : i128) : i128
  // CHECK-NEXT: %[[ALLOCA:.*]] = llvm.alloca %[[SIZE]] x i8 : (i128) -> !llvm.ptr
  %size = llvm.mlir.constant(18446744073709551616 : i128) : i128
  %alloca = llvm.alloca %size x i8 : (i128) -> !llvm.ptr
  // CHECK-NEXT: llvm.return %[[ALLOCA]] : !llvm.ptr
  llvm.return %alloca : !llvm.ptr
}

// -----

// CHECK-LABEL: fold_extractvalue
llvm.func @fold_extractvalue() -> i32 {
  //  CHECK-DAG: %[[C0:.*]] = arith.constant 0 : i32
  %c0 = arith.constant 0 : i32
  //  CHECK-DAG: %[[C1:.*]] = arith.constant 1 : i32
  %c1 = arith.constant 1 : i32

  %0 = llvm.mlir.undef : !llvm.struct<(i32, i32)>

  // CHECK-NOT: insertvalue
  %1 = llvm.insertvalue %c0, %0[0] : !llvm.struct<(i32, i32)>
  %2 = llvm.insertvalue %c1, %1[1] : !llvm.struct<(i32, i32)>

  // CHECK-NOT: extractvalue
  %3 = llvm.extractvalue %2[0] : !llvm.struct<(i32, i32)>
  %4 = llvm.extractvalue %2[1] : !llvm.struct<(i32, i32)>

  //     CHECK: llvm.add %[[C0]], %[[C1]]
  %5 = llvm.add %3, %4 : i32
  llvm.return %5 : i32
}

// -----

// CHECK-LABEL: fold_extractvalue(
//  CHECK-SAME:     %[[arg1:.*]]: i32, %[[arg2:.*]]: i32, %[[arg3:.*]]: i32)
//  CHECK-NEXT:   llvm.return %[[arg1]] : i32
llvm.func @fold_extractvalue(%arg1: i32, %arg2: i32, %arg3: i32) -> i32{
  %3 = llvm.mlir.undef : !llvm.struct<(struct<(i32, i32, i32)>, struct<(i32, i32)>)>
  %5 = llvm.mlir.undef : !llvm.struct<(i32, i32, i32)>
  %6 = llvm.insertvalue %arg1, %5[0] : !llvm.struct<(i32, i32, i32)>
  %7 = llvm.insertvalue %arg1, %6[1] : !llvm.struct<(i32, i32, i32)>
  %8 = llvm.insertvalue %arg1, %7[2] : !llvm.struct<(i32, i32, i32)>
  %11 = llvm.insertvalue %8, %3[0] : !llvm.struct<(struct<(i32, i32, i32)>, struct<(i32, i32)>)>
  %13 = llvm.extractvalue %11[0, 0] : !llvm.struct<(struct<(i32, i32, i32)>, struct<(i32, i32)>)>
  llvm.return %13 : i32
}

// -----

// CHECK-LABEL: no_fold_extractvalue
llvm.func @no_fold_extractvalue(%arr: !llvm.array<4 x f32>) -> f32 {
  %f0 = arith.constant 0.0 : f32
  %0 = llvm.mlir.undef : !llvm.array<4 x !llvm.array<4 x f32>>

  // CHECK-NOT: insertvalue
  // CHECK: extractvalue
  %1 = llvm.insertvalue %f0, %0[0, 0] : !llvm.array<4 x !llvm.array<4 x f32>>
  %2 = llvm.insertvalue %arr, %1[0] : !llvm.array<4 x !llvm.array<4 x f32>>
  %3 = llvm.extractvalue %2[0, 0] : !llvm.array<4 x !llvm.array<4 x f32>>

  llvm.return %3 : f32
}

// -----

// CHECK-LABEL: fold_nested_extractvalue
// CHECK-SAME:     %[[arg1:.*]]: i32, %[[arg2:.*]]: i32)
// CHECK-NOT: insertvalue
// CHECK-NOT: extractvalue
// CHECK: llvm.return %[[arg1]] : i32
llvm.func @fold_nested_extractvalue(%arg1: i32, %arg2: i32) -> i32 {
  %0 = llvm.mlir.undef : !llvm.struct<(struct<(i32, i32)>, i32)>
  %1 = llvm.insertvalue %arg1, %0[0, 0] : !llvm.struct<(struct<(i32, i32)>, i32)>
  %2 = llvm.insertvalue %arg2, %1[0, 1] : !llvm.struct<(struct<(i32, i32)>, i32)>
  %3 = llvm.extractvalue %2[0, 0] : !llvm.struct<(struct<(i32, i32)>, i32)>
  llvm.return %3 : i32
}

// -----

// CHECK-LABEL: fold_unrelated_extractvalue
llvm.func @fold_unrelated_extractvalue(%arr: !llvm.array<4 x f32>) -> f32 {
  %f0 = arith.constant 0.0 : f32
  // CHECK-NOT: insertvalue
  // CHECK: extractvalue
  %2 = llvm.insertvalue %f0, %arr[0] : !llvm.array<4 x f32>
  %3 = llvm.extractvalue %2[1] : !llvm.array<4 x f32>
  llvm.return %3 : f32
}

// -----
// CHECK-LABEL: fold_extract_extractvalue
llvm.func @fold_extract_extractvalue(%arr: !llvm.struct<(i64, array<1 x ptr<1>>)>) -> !llvm.ptr<1> {
  // CHECK: llvm.extractvalue %{{.*}}[1, 0]
  // CHECK-NOT: extractvalue
  %a = llvm.extractvalue %arr[1] : !llvm.struct<(i64, array<1 x ptr<1>>)>
  %b = llvm.extractvalue %a[0] : !llvm.array<1 x ptr<1>>
  llvm.return %b : !llvm.ptr<1>
}

// -----

// CHECK-LABEL: fold_extract_const_array
// CHECK-NOT: extractvalue
// CHECK:  llvm.mlir.constant(5.000000e-01 : f64)
llvm.func @fold_extract_const_array() -> f64 {
  %a = llvm.mlir.constant(dense<[-8.900000e+01, 5.000000e-01]> : tensor<2xf64>) : !llvm.array<2 x f64>
  %b = llvm.extractvalue %a[1] : !llvm.array<2 x f64>
  llvm.return %b : f64
}

// -----

// CHECK-LABEL: fold_extract_const_struct
llvm.func @fold_extract_const_struct() -> i32 {
  // CHECK-NOT: extractvalue
  // CHECK: llvm.mlir.constant(2 : i32)
  %a = llvm.mlir.constant([1 : i16, 2 : i32]) : !llvm.struct<(i16, i32)>
  %b = llvm.extractvalue %a[1] : !llvm.struct<(i16, i32)>
  llvm.return %b : i32
}

// -----

// CHECK-LABEL: fold_extract_splat
// CHECK-NOT: extractvalue
// CHECK: llvm.mlir.constant(-8.900000e+01 : f64)
llvm.func @fold_extract_splat() -> f64 {
  %a = llvm.mlir.constant(dense<-8.900000e+01> : tensor<2xf64>) : !llvm.array<2 x f64>
  %b = llvm.extractvalue %a[1] : !llvm.array<2 x f64>
  llvm.return %b : f64
}

// -----

// CHECK-LABEL: fold_extract_splat_nested
llvm.func @fold_extract_splat_nested() -> i32 {
  // CHECK-NOT: extractvalue
  // CHECK: llvm.mlir.constant(1 : i32)
  %a = llvm.mlir.constant(dense<(0, 1)> : tensor<2xcomplex<i32>>) : !llvm.array<2 x !llvm.struct<(i32, i32)>>
  %b = llvm.extractvalue %a[1, 1] : !llvm.array<2 x !llvm.struct<(i32, i32)>>
  llvm.return %b : i32
}

// -----

// CHECK-LABEL: fold_extract_sparse
llvm.func @fold_extract_sparse() -> f32 {
  // CHECK-NOT: extractvalue
  // CHECK-DAG: %[[C0:.*]] = llvm.mlir.constant(0.000000e+00 : f32)
  // CHECK-DAG: %[[C42:.*]] = llvm.mlir.constant(4.200000e+01 : f32)
  %0 = llvm.mlir.constant(sparse<[0], [4.2e+01]> : tensor<4xf32>) : !llvm.array<4 x f32>
  %1 = llvm.extractvalue %0[0] : !llvm.array<4 x f32>
  %2 = llvm.extractvalue %0[1] : !llvm.array<4 x f32>
  // CHECK: llvm.fadd %[[C42]], %[[C0]]
  %3 = llvm.fadd %1, %2 : f32
  llvm.return %3 : f32
}

// -----

// CHECK-LABEL: no_fold_extract_splat_rank_mismatch
llvm.func @no_fold_extract_splat_rank_mismatch() -> vector<2xi32> {
  %0 = llvm.mlir.constant(dense<12> : vector<2xi32>) : vector<2xi32>
  %1 = llvm.mlir.constant(dense<23> : vector<4x2xi32>) : !llvm.array<4 x vector<2xi32>>
  // CHECK: extractvalue
  %2 = llvm.extractvalue %1[0] : !llvm.array<4 x vector<2xi32>>
  %3 = llvm.shl %0, %2 : vector<2xi32>
  llvm.return %3 : vector<2xi32>
}

// -----

// CHECK-LABEL: no_fold_extract_sparse_rank_mismatch
llvm.func @no_fold_extract_sparse_rank_mismatch() -> vector<2xi32> {
  %0 = llvm.mlir.constant(dense<12> : vector<2xi32>) : vector<2xi32>
  %1 = llvm.mlir.constant(sparse<[[0, 0]], [23]> : vector<4x2xi32>) : !llvm.array<4 x vector<2xi32>>
  // CHECK: extractvalue
  %2 = llvm.extractvalue %1[0] : !llvm.array<4 x vector<2xi32>>
  %3 = llvm.shl %0, %2 : vector<2xi32>
  llvm.return %3 : vector<2xi32>
}

// -----

// CHECK-LABEL: fold_zero
llvm.func @fold_zero() -> i32 {
  // CHECK-NOT: insertvalue
  // CHECK-NOT: extractvalue
  // CHECK: %[[ZERO:.*]] = llvm.mlir.zero : i32
  %0 = llvm.mlir.zero : !llvm.struct<(i16, i32)>

  %1 = llvm.mlir.undef : !llvm.array<2 x !llvm.struct<(i16, i32)>>
  %2 = llvm.insertvalue %0, %1[0] : !llvm.array<2 x !llvm.struct<(i16, i32)>>
  %3 = llvm.extractvalue %2[0, 1] : !llvm.array<2 x !llvm.struct<(i16, i32)>>
  // CHECK: llvm.return %[[ZERO]]
  llvm.return %3 : i32
}

// -----

llvm.func @use_struct(!llvm.struct<(i16, i32)>)

// CHECK-LABEL: fold_undef
llvm.func @fold_undef() -> i32 {
  // CHECK-NOT: insertvalue
  // CHECK-NOT: extractvalue
  // CHECK-DAG: %[[UNDEF_I32:.*]] = llvm.mlir.undef : i32
  // CHECK-DAG: %[[UNDEF_STRUCT:.*]] = llvm.mlir.undef : !llvm.struct<(i16, i32)>
  %0 = llvm.mlir.undef : !llvm.struct<(i8, !llvm.struct<(i16, i32)>)>

  %1 = llvm.extractvalue %0[1] : !llvm.struct<(i8, !llvm.struct<(i16, i32)>)>
  // CHECK: llvm.call @use_struct(%[[UNDEF_STRUCT]])
  llvm.call @use_struct(%1) : (!llvm.struct<(i16, i32)>) -> ()

  %2 = llvm.extractvalue %0[1, 1] : !llvm.struct<(i8, !llvm.struct<(i16, i32)>)>
  // CHECK: llvm.return %[[UNDEF_I32]]
  llvm.return %2 : i32
}

// -----

llvm.func @use_array(!llvm.array<8 x f32>)

// CHECK-LABEL: fold_poison
llvm.func @fold_poison() -> f32 {
  // CHECK-NOT: insertvalue
  // CHECK-NOT: extractvalue
  // CHECK-DAG: %[[POISON_F32:.*]] = llvm.mlir.poison : f32
  // CHECK-DAG: %[[POISON_ARRAY:.*]] = llvm.mlir.poison : !llvm.array<8 x f32>
  %0 = llvm.mlir.poison : !llvm.array<2 x !llvm.array<8 x f32>>

  %1 = llvm.extractvalue %0[1] : !llvm.array<2 x !llvm.array<8 x f32>>
  // CHECK: llvm.call @use_array(%[[POISON_ARRAY]])
  llvm.call @use_array(%1) : (!llvm.array<8 x f32>) -> ()

  %2 = llvm.extractvalue %0[1, 1] : !llvm.array<2 x !llvm.array<8 x f32>>
  // CHECK: llvm.return %[[POISON_F32]]
  llvm.return %2 : f32
}

// -----

// CHECK-LABEL: fold_bitcast
// CHECK-SAME: %[[ARG:[[:alnum:]]+]]
// CHECK-NEXT: llvm.return %[[ARG]]
llvm.func @fold_bitcast(%x : !llvm.ptr) -> !llvm.ptr {
  %c = llvm.bitcast %x : !llvm.ptr to !llvm.ptr
  llvm.return %c : !llvm.ptr
}

// -----

// CHECK-LABEL: fold_bitcast2
// CHECK-SAME: %[[ARG:[[:alnum:]]+]]
// CHECK-NEXT: llvm.return %[[ARG]]
llvm.func @fold_bitcast2(%x : i32) -> i32 {
  %c = llvm.bitcast %x : i32 to f32
  %d = llvm.bitcast %c : f32 to i32
  llvm.return %d : i32
}

// -----

// CHECK-LABEL: fold_bitcast_chain
// CHECK-SAME: %[[ARG:[[:alnum:]]+]]
llvm.func @fold_bitcast_chain(%x : i32) -> vector<2xi16> {
  %c = llvm.bitcast %x : i32 to f32
  %d = llvm.bitcast %c : f32 to vector<2xi16>
  // CHECK: %[[BITCAST:.*]] = llvm.bitcast %[[ARG]] : i32 to vector<2xi16>
  // CHECK: llvm.return %[[BITCAST]]
  llvm.return %d : vector<2xi16>
}

// -----

// CHECK-LABEL: fold_addrcast
// CHECK-SAME: %[[ARG:[[:alnum:]]+]]
// CHECK-NEXT: llvm.return %[[ARG]]
llvm.func @fold_addrcast(%x : !llvm.ptr) -> !llvm.ptr {
  %c = llvm.addrspacecast %x : !llvm.ptr to !llvm.ptr
  llvm.return %c : !llvm.ptr
}

// -----

// CHECK-LABEL: fold_addrcast2
// CHECK-SAME: %[[ARG:[[:alnum:]]+]]
// CHECK-NEXT: llvm.return %[[ARG]]
llvm.func @fold_addrcast2(%x : !llvm.ptr) -> !llvm.ptr {
  %c = llvm.addrspacecast %x : !llvm.ptr to !llvm.ptr<5>
  %d = llvm.addrspacecast %c : !llvm.ptr<5> to !llvm.ptr
  llvm.return %d : !llvm.ptr
}

// -----

// CHECK-LABEL: fold_addrcast_chain
// CHECK-SAME: %[[ARG:[[:alnum:]]+]]
llvm.func @fold_addrcast_chain(%x : !llvm.ptr) -> !llvm.ptr<2> {
  %c = llvm.addrspacecast %x : !llvm.ptr to !llvm.ptr<1>
  %d = llvm.addrspacecast %c : !llvm.ptr<1> to !llvm.ptr<2>
  // CHECK: %[[ADDRCAST:.*]] = llvm.addrspacecast %[[ARG]] : !llvm.ptr to !llvm.ptr<2>
  // CHECK: llvm.return %[[ADDRCAST]]
  llvm.return %d : !llvm.ptr<2>
}

// -----

// CHECK-LABEL: fold_gep
// CHECK-SAME: %[[ARG:[[:alnum:]]+]]
// CHECK-NEXT: llvm.return %[[ARG]]
llvm.func @fold_gep(%x : !llvm.ptr) -> !llvm.ptr {
  %c0 = arith.constant 0 : i32
  %c = llvm.getelementptr %x[%c0] : (!llvm.ptr, i32) -> !llvm.ptr, i8
  llvm.return %c : !llvm.ptr
}

// -----

// CHECK-LABEL: fold_gep_inrange
// CHECK-SAME: %[[ARG:[[:alnum:]]+]]
// CHECK-NEXT: %[[GEP:.*]] = llvm.getelementptr inrange <i64, -4, 4> %[[ARG]][0]
// CHECK-NEXT: llvm.return %[[GEP]]
llvm.func @fold_gep_inrange(%x : !llvm.ptr) -> !llvm.ptr {
  %0 = llvm.getelementptr inrange <i64, -4, 4> %x[0] : (!llvm.ptr) -> !llvm.ptr, i8
  llvm.return %0 : !llvm.ptr
}

// -----

// CHECK-LABEL: fold_gep_neg
// CHECK-SAME: %[[ARG:[[:alnum:]]+]]
// CHECK-NEXT: %[[RES:.*]] = llvm.getelementptr inbounds %[[ARG]][0, 1]
// CHECK-NEXT: llvm.return %[[RES]]
llvm.func @fold_gep_neg(%x : !llvm.ptr) -> !llvm.ptr {
  %c0 = arith.constant 0 : i32
  %0 = llvm.getelementptr inbounds %x[%c0, 1] : (!llvm.ptr, i32) -> !llvm.ptr, !llvm.struct<(i32, i32)>
  llvm.return %0 : !llvm.ptr
}

// -----

// CHECK-LABEL: fold_gep_canon
// CHECK-SAME: %[[ARG:[[:alnum:]]+]]
// CHECK-NEXT: %[[RES:.*]] = llvm.getelementptr %[[ARG]][2]
// CHECK-NEXT: llvm.return %[[RES]]
llvm.func @fold_gep_canon(%x : !llvm.ptr) -> !llvm.ptr {
  %c2 = arith.constant 2 : i32
  %c = llvm.getelementptr %x[%c2] : (!llvm.ptr, i32) -> !llvm.ptr, i8
  llvm.return %c : !llvm.ptr
}

// -----

// CHECK-LABEL: fold_gep_all_zero
// CHECK-SAME: %[[ARG:[[:alnum:]]+]]
// CHECK-NEXT: llvm.return %[[ARG]] : !llvm.ptr
llvm.func @fold_gep_all_zero(%x : !llvm.ptr) -> !llvm.ptr {
  %0 = llvm.getelementptr %x[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<(i32, i32)>
  llvm.return %0 : !llvm.ptr
}

// -----

// CHECK-LABEL: fold_gep_vector_zero
// CHECK-SAME: %[[ARG:[[:alnum:]]+]]: vector<4x!llvm.ptr>
// CHECK-NEXT: llvm.return %[[ARG]] : vector<4x!llvm.ptr>
llvm.func @fold_gep_vector_zero(%p : vector<4x!llvm.ptr>) -> vector<4x!llvm.ptr> {
  %zero = llvm.mlir.zero : vector<4xi64>
  %v = llvm.getelementptr %p[%zero] : (vector<4x!llvm.ptr>, vector<4xi64>) -> vector<4x!llvm.ptr>, i8
  llvm.return %v : vector<4x!llvm.ptr>
}

// -----

// CHECK-LABEL: fold_gep_vector_splat_neg
// CHECK-SAME: %[[ARG:[[:alnum:]]+]]: !llvm.ptr
// CHECK-NEXT: %[[ZERO:.*]] = llvm.mlir.zero : vector<4xi64>
// CHECK-NEXT: %[[RES:.*]] = llvm.getelementptr %[[ARG]][%[[ZERO]]] : (!llvm.ptr, vector<4xi64>) -> vector<4x!llvm.ptr>, i8
// CHECK-NEXT: llvm.return %[[RES]] : vector<4x!llvm.ptr>
llvm.func @fold_gep_vector_splat_neg(%x : !llvm.ptr) -> vector<4x!llvm.ptr> {
  %zero = llvm.mlir.zero : vector<4xi64>
  %v = llvm.getelementptr %x[%zero] : (!llvm.ptr, vector<4xi64>) -> vector<4x!llvm.ptr>, i8
  llvm.return %v : vector<4x!llvm.ptr>
}

// -----

// CHECK-LABEL: fold_shufflevector
// CHECK-SAME: %[[ARG1:[[:alnum:]]+]]: vector<1xf32>, %[[ARG2:[[:alnum:]]+]]: vector<1xf32>
llvm.func @fold_shufflevector(%v1 : vector<1xf32>, %v2 : vector<1xf32>) -> vector<1xf32> {
  // CHECK-NOT: llvm.shufflevector
  %c = llvm.shufflevector %v1, %v2 [0] : vector<1xf32>
  // CHECK: llvm.return %[[ARG1]]
  llvm.return %c : vector<1xf32>
}

// -----

// Check that LLVM constants participate in cross-dialect constant folding. The
// resulting constant is created in the arith dialect because the last folded
// operation belongs to it.
// CHECK-LABEL: llvm_constant
llvm.func @llvm_constant() -> i32 {
  // CHECK-NOT: llvm.mlir.constant
  %0 = llvm.mlir.constant(40 : i32) : i32
  %1 = llvm.mlir.constant(42 : i32) : i32
  // CHECK: %[[RES:.*]] = arith.constant 82 : i32
  // CHECK-NOT: arith.addi
  %2 = arith.addi %0, %1 : i32
  // CHECK: return %[[RES]]
  llvm.return %2 : i32
}

// -----

// CHECK-LABEL: load_dce
// CHECK-NEXT: llvm.return
llvm.func @load_dce(%x : !llvm.ptr) {
  %0 = llvm.load %x : !llvm.ptr -> i8
  llvm.return
}

// -----

llvm.mlir.global external @fp() : !llvm.ptr

// CHECK-LABEL: addr_dce
// CHECK-NEXT: llvm.return
llvm.func @addr_dce(%x : !llvm.ptr) {
  %0 = llvm.mlir.addressof @fp : !llvm.ptr
  llvm.return
}

// -----

// CHECK-LABEL: alloca_dce
// CHECK-NEXT: llvm.return
llvm.func @alloca_dce() {
  %c1_i64 = arith.constant 1 : i64
  %0 = llvm.alloca %c1_i64 x i32 : (i64) -> !llvm.ptr
  llvm.return
}

// -----

// CHECK-LABEL: func @volatile_load
llvm.func @volatile_load(%x : !llvm.ptr) {
  // A volatile load may have side-effects such as a write operation to arbitrary memory.
  // Make sure it is not removed.
  // CHECK: llvm.load volatile
  %0 = llvm.load volatile %x : !llvm.ptr -> i8
  // Same with monotonic atomics and any stricter modes.
  // CHECK: llvm.load %{{.*}} atomic monotonic
  %2 = llvm.load %x atomic monotonic <alignment = 1> : !llvm.ptr -> i8
  // But not unordered!
  // CHECK-NOT: llvm.load %{{.*}} atomic unordered
  %3 = llvm.load %x  atomic unordered <alignment = 1> : !llvm.ptr -> i8
  llvm.return
}

// -----

// CHECK-LABEL: func @inline_asm_side_effects
llvm.func @inline_asm_side_effects(%x : i32) {
  // CHECK-NOT: llvm.inline_asm "pure inline asm"
  llvm.inline_asm "pure inline asm", "r" %x : (i32) -> ()
  // CHECK: llvm.inline_asm has_side_effects "inline asm with side effects"
  llvm.inline_asm has_side_effects "inline asm with side effects", "r" %x : (i32) -> ()
  llvm.return
}

// -----

// CHECK-LABEL: func @metadata_as_value_dedup
llvm.func @metadata_as_value_dedup() -> i32 {
  // CHECK: %[[MD:.*]] = llvm.mlir.metadata_as_value #llvm.md_node<#llvm.md_string<"sp">>
  // CHECK-NOT: llvm.mlir.metadata_as_value
  %0 = llvm.mlir.metadata_as_value #llvm.md_node<#llvm.md_string<"sp">>
  %1 = llvm.mlir.metadata_as_value #llvm.md_node<#llvm.md_string<"sp">>
  // CHECK: llvm.call_intrinsic "llvm.read_register.i32"(%[[MD]])
  %2 = llvm.call_intrinsic "llvm.read_register.i32"(%0) : (!llvm.metadata) -> i32
  // CHECK: llvm.call_intrinsic "llvm.read_register.i32"(%[[MD]])
  %3 = llvm.call_intrinsic "llvm.read_register.i32"(%1) : (!llvm.metadata) -> i32
  %4 = llvm.add %2, %3 : i32
  llvm.return %4 : i32
}

// -----

// `inttoptr(ptrtoint(x))` must NOT be folded to `x`, even when the integer is
// wide enough to hold every bit of the pointer: the pointer produced by
// `inttoptr` may carry different (potentially wider) provenance than `x`, so
// an access that is well-defined through the round-tripped pointer may be
// undefined through `x`. Doing this fold in InstCombine is a known LLVM
// miscompile. See:
//  - https://github.com/llvm/llvm-project/issues/33896
//  - https://groups.google.com/g/llvm-dev/c/tol05fa7PU0
//  - https://alive2.llvm.org/ce/z/SboEbP
//  - https://github.com/llvm/llvm-project/pull/234302

// CHECK-LABEL: llvm.func @no_fold_inttoptr_ptrtoint
// CHECK-SAME: (%[[PTR:.*]]: !llvm.ptr)
llvm.func @no_fold_inttoptr_ptrtoint(%ptr: !llvm.ptr) -> !llvm.ptr {
  // CHECK: %[[INT:.*]] = llvm.ptrtoint %[[PTR]] : !llvm.ptr to i64
  // CHECK: %[[RES:.*]] = llvm.inttoptr %[[INT]] : i64 to !llvm.ptr
  // CHECK: llvm.return %[[RES]] : !llvm.ptr
  %0 = llvm.ptrtoint %ptr : !llvm.ptr to i64
  %1 = llvm.inttoptr %0 : i64 to !llvm.ptr
  llvm.return %1 : !llvm.ptr
}

// -----

// A chain of branches to single-predecessor blocks merges into one block.
// CHECK-LABEL: llvm.func @br_merge_single_pred_chain
// CHECK-NOT: llvm.br
// CHECK: %[[V:.*]] = llvm.add %{{.*}}, %{{.*}} : i32
// CHECK: llvm.return %[[V]] : i32
llvm.func @br_merge_single_pred_chain(%arg0 : i32) -> i32 {
  llvm.br ^bb1
^bb1:
  %0 = llvm.add %arg0, %arg0 : i32
  llvm.br ^bb2
^bb2:
  llvm.return %0 : i32
}

// -----

// The successor has two predecessors, so the branch stays.
// CHECK-LABEL: llvm.func @br_no_merge_multi_pred
// CHECK: llvm.cond_br
// CHECK: llvm.br ^bb2
// CHECK: %[[V:.*]] = llvm.add %{{.*}}, %{{.*}} : i32
llvm.func @br_no_merge_multi_pred(%cond : i1, %arg0 : i32) -> i32 {
  llvm.cond_br %cond, ^bb1, ^bb2
^bb1:
  llvm.br ^bb2
^bb2:
  %0 = llvm.add %arg0, %arg0 : i32
  llvm.return %0 : i32
}

// -----

// A branch to its own block stays.
// CHECK-LABEL: llvm.func @br_no_merge_self_loop
// CHECK: llvm.br ^bb1
llvm.func @br_no_merge_self_loop(%arg0 : i32) -> i32 {
  llvm.br ^bb0
^bb0:
  %0 = llvm.add %arg0, %arg0 : i32
  llvm.br ^bb0
}

// -----

// Block arguments of the merged block are replaced by the branch operands.
// CHECK-LABEL: llvm.func @br_merge_block_args
// CHECK: %[[V:.*]] = llvm.add %{{.*}}, %{{.*}} : i32
// CHECK: llvm.return %[[V]] : i32
llvm.func @br_merge_block_args(%arg0 : i32) -> i32 {
  llvm.br ^bb1(%arg0 : i32)
^bb1(%x : i32):
  %0 = llvm.add %x, %x : i32
  llvm.return %0 : i32
}

// -----

// Merging would drop the loop annotation on the branch, so it stays.
// CHECK-LABEL: llvm.func @br_no_merge_loop_annotation
// CHECK: llvm.br ^bb1 loop_annotation
llvm.func @br_no_merge_loop_annotation() {
  llvm.br ^bb1 loop_annotation = #llvm.loop_annotation<disableNonforced = true>
^bb1:
  llvm.return
}

// -----

// A block tag means the successor block address is taken, so it stays.
// CHECK-LABEL: llvm.func @br_no_merge_blocktag
// CHECK: llvm.br ^bb1
// CHECK: llvm.blocktag
llvm.func @br_no_merge_blocktag() {
  llvm.br ^bb1
^bb1:
  llvm.blocktag <id = 1>
  llvm.return
}

// -----

// Block arguments of the merged block are replaced by the branch
// operands, one per argument.
// CHECK-LABEL: llvm.func @br_merge_multiple_block_args
// CHECK-NOT: llvm.br
// CHECK: %[[V:.*]] = llvm.add %arg0, %arg1 : i32
// CHECK: llvm.return %[[V]] : i32
llvm.func @br_merge_multiple_block_args(%arg0 : i32, %arg1 : i32) -> i32 {
  llvm.br ^bb1(%arg0, %arg1 : i32, i32)
^bb1(%x : i32, %y : i32):
  %0 = llvm.add %x, %y : i32
  llvm.return %0 : i32
}

// -----

// A successor holding only its terminator still merges.
// CHECK-LABEL: llvm.func @br_merge_empty_successor
// CHECK-NOT: llvm.br
// CHECK: llvm.return %arg0 : i32
llvm.func @br_merge_empty_successor(%arg0 : i32) -> i32 {
  llvm.br ^bb1
^bb1:
  llvm.return %arg0 : i32
}

// -----

// Check folder for x + (y - x) = y
// CHECK-LABEL: llvm.func @fold_add_rhs
// CHECK-SAME: %[[x:[[:alnum:]]+]]
// CHECK-SAME: %[[y:[[:alnum:]]+]]
// CHECK-NOT: %[[x]]
// CHECK-NEXT: llvm.return %[[y]] : i32
llvm.func @fold_add_rhs(%arg0: i32, %arg1: i32) -> i32 {
  %sub = llvm.sub %arg1, %arg0 : i32
  %add = llvm.add %arg0, %sub : i32
  llvm.return %add : i32
}

// -----

// Check folder for (y - x) + x = y
// CHECK-LABEL: llvm.func @fold_add_lhs
// CHECK-SAME: %[[x:[[:alnum:]]+]]
// CHECK-SAME: %[[y:[[:alnum:]]+]]
// CHECK-NOT: %[[x]]
// CHECK-NEXT: llvm.return %[[y]] : i32
llvm.func @fold_add_lhs(%arg0: i32, %arg1: i32) -> i32 {
  %sub = llvm.sub %arg1, %arg0 : i32
  %add = llvm.add %sub, %arg0 : i32
  llvm.return %add : i32
}

// -----

// Check folder for (x + y) - y = x
// CHECK-LABEL: llvm.func @fold_sub_part1
// CHECK-SAME: %[[x:[[:alnum:]]+]]
// CHECK-SAME: %[[y:[[:alnum:]]+]]
// CHECK-NOT: %[[y]]
// CHECK-NEXT: llvm.return %[[x]] : i32
llvm.func @fold_sub_part1(%arg0: i32, %arg1: i32) -> i32 {
  %add = llvm.add %arg0, %arg1 : i32
  %sub = llvm.sub %add, %arg1 : i32
  llvm.return %sub : i32
}

// -----

// Check folder for (y + x) - y = x
// CHECK-LABEL: llvm.func @fold_sub_part2
// CHECK-SAME: %[[x:[[:alnum:]]+]]
// CHECK-SAME: %[[y:[[:alnum:]]+]]
// CHECK-NOT: %[[y]]
// CHECK-NEXT: llvm.return %[[x]] : i32
llvm.func @fold_sub_part2(%arg0: i32, %arg1: i32) -> i32 {
  %add = llvm.add %arg1, %arg0 : i32
  %sub = llvm.sub %add, %arg1 : i32
  llvm.return %sub : i32
}

// -----

// CHECK-LABEL: llvm.func @fold_sadd_sat_zero_rhs
// CHECK-SAME: %[[x:[[:alnum:]]+]]
// CHECK-NOT: llvm.intr.sadd.sat
// CHECK: llvm.return %[[x]] : i32
llvm.func @fold_sadd_sat_zero_rhs(%x: i32) -> i32 {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %0 = llvm.intr.sadd.sat(%x, %c0) : (i32, i32) -> i32
  llvm.return %0 : i32
}

// -----

// CHECK-LABEL: llvm.func @fold_sadd_sat_zero_lhs
// CHECK-SAME: %[[x:[[:alnum:]]+]]
// CHECK-NOT: llvm.intr.sadd.sat
// CHECK: llvm.return %[[x]] : i32
llvm.func @fold_sadd_sat_zero_lhs(%x: i32) -> i32 {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %0 = llvm.intr.sadd.sat(%c0, %x) : (i32, i32) -> i32
  llvm.return %0 : i32
}

// -----

// CHECK-LABEL: llvm.func @fold_uadd_sat_zero_rhs
// CHECK-SAME: %[[x:[[:alnum:]]+]]
// CHECK-NOT: llvm.intr.uadd.sat
// CHECK: llvm.return %[[x]] : i32
llvm.func @fold_uadd_sat_zero_rhs(%x: i32) -> i32 {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %0 = llvm.intr.uadd.sat(%x, %c0) : (i32, i32) -> i32
  llvm.return %0 : i32
}

// -----

// CHECK-LABEL: llvm.func @fold_uadd_sat_zero_lhs
// CHECK-SAME: %[[x:[[:alnum:]]+]]
// CHECK-NOT: llvm.intr.uadd.sat
// CHECK: llvm.return %[[x]] : i32
llvm.func @fold_uadd_sat_zero_lhs(%x: i32) -> i32 {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %0 = llvm.intr.uadd.sat(%c0, %x) : (i32, i32) -> i32
  llvm.return %0 : i32
}

// -----

// CHECK-LABEL: llvm.func @fold_ssub_sat_zero_rhs
// CHECK-SAME: %[[x:[[:alnum:]]+]]
// CHECK-NOT: llvm.intr.ssub.sat
// CHECK: llvm.return %[[x]] : i32
llvm.func @fold_ssub_sat_zero_rhs(%x: i32) -> i32 {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %0 = llvm.intr.ssub.sat(%x, %c0) : (i32, i32) -> i32
  llvm.return %0 : i32
}

// -----

// CHECK-LABEL: llvm.func @fold_usub_sat_zero_rhs
// CHECK-SAME: %[[x:[[:alnum:]]+]]
// CHECK-NOT: llvm.intr.usub.sat
// CHECK: llvm.return %[[x]] : i32
llvm.func @fold_usub_sat_zero_rhs(%x: i32) -> i32 {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %0 = llvm.intr.usub.sat(%x, %c0) : (i32, i32) -> i32
  llvm.return %0 : i32
}

// -----

// CHECK-LABEL: llvm.func @fold_usub_sat_zero_rhs_vector
// CHECK-SAME: %[[x:[[:alnum:]]+]]
// CHECK-NOT: llvm.intr.usub.sat
// CHECK: llvm.return %[[x]] : vector<4xi32>
llvm.func @fold_usub_sat_zero_rhs_vector(%x: vector<4xi32>) -> vector<4xi32> {
  %c0 = llvm.mlir.constant(dense<0> : vector<4xi32>) : vector<4xi32>
  %0 = llvm.intr.usub.sat(%x, %c0) : (vector<4xi32>, vector<4xi32>) -> vector<4xi32>
  llvm.return %0 : vector<4xi32>
}

// -----

// CHECK-LABEL: llvm.func @do_not_fold_ssub_sat_zero_lhs
// CHECK: llvm.intr.ssub.sat
llvm.func @do_not_fold_ssub_sat_zero_lhs(%x: i32) -> i32 {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %0 = llvm.intr.ssub.sat(%c0, %x) : (i32, i32) -> i32
  llvm.return %0 : i32
}

// -----

// CHECK-LABEL: llvm.func @do_not_fold_usub_sat_zero_lhs
// CHECK: llvm.intr.usub.sat
llvm.func @do_not_fold_usub_sat_zero_lhs(%x: i32) -> i32 {
  %c0 = llvm.mlir.constant(0 : i32) : i32
  %0 = llvm.intr.usub.sat(%c0, %x) : (i32, i32) -> i32
  llvm.return %0 : i32
}
