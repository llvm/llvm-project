// RUN: mlir-translate -mlir-to-llvmir -split-input-file %s | FileCheck %s

// A map's extent counts objects, whose allocation size includes ABI padding.
// This matters for both statically typed arrays and pointer-based sections.

// CHECK: @.offload_sizes = private unnamed_addr constant [2 x i64] [i64 16, i64 64]
// CHECK-LABEL: define void @array_bounds(
module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"], llvm.target_triple = "x86_64-unknown-linux-gnu", llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f80, dense<[128, 128]> : vector<2xi64>>>} {
  llvm.func @array_bounds(%a : !llvm.ptr, %b : !llvm.ptr) {
    %zero = llvm.mlir.constant(0 : i64) : i64
    %one = llvm.mlir.constant(1 : i64) : i64
    %last = llvm.mlir.constant(3 : i64) : i64
    %count = llvm.mlir.constant(4 : i64) : i64
    %bounds = omp.map.bounds lower_bound(%zero : i64) upper_bound(%last : i64) extent(%count : i64) stride(%one : i64) start_idx(%zero : i64)
    %ma = omp.map.info var_ptr(%a : !llvm.ptr, !llvm.array<4 x i17>) map_clauses(tofrom) capture(ByRef) bounds(%bounds) -> !llvm.ptr
    %mb = omp.map.info var_ptr(%b : !llvm.ptr, !llvm.array<4 x f80>) map_clauses(tofrom) capture(ByRef) bounds(%bounds) -> !llvm.ptr
    omp.target_data map_entries(%ma, %mb : !llvm.ptr, !llvm.ptr) {
      omp.terminator
    }
    llvm.return
  }
}

// -----

// CHECK: @.offload_sizes = private unnamed_addr constant [2 x i64] [i64 12, i64 48]
// CHECK-LABEL: define void @pointer_bounds(
module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"], llvm.target_triple = "x86_64-unknown-linux-gnu", llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f80, dense<[128, 128]> : vector<2xi64>>>} {
  llvm.func @pointer_bounds(%a : !llvm.ptr, %b : !llvm.ptr) {
    %zero = llvm.mlir.constant(0 : i64) : i64
    %one = llvm.mlir.constant(1 : i64) : i64
    %last = llvm.mlir.constant(2 : i64) : i64
    %count = llvm.mlir.constant(3 : i64) : i64
    %bounds = omp.map.bounds lower_bound(%zero : i64) upper_bound(%last : i64) extent(%count : i64) stride(%one : i64) start_idx(%zero : i64)
    %ma = omp.map.info var_ptr(%a : !llvm.ptr, i17) map_clauses(tofrom) capture(ByRef) bounds(%bounds) -> !llvm.ptr
    %mb = omp.map.info var_ptr(%b : !llvm.ptr, f80) map_clauses(tofrom) capture(ByRef) bounds(%bounds) -> !llvm.ptr
    omp.target_data map_entries(%ma, %mb : !llvm.ptr, !llvm.ptr) {
      omp.terminator
    }
    llvm.return
  }
}

// -----

// CHECK: @.offload_sizes = private unnamed_addr constant [2 x i64] [i64 8, i64 32]
// CHECK-LABEL: define void @whole_array_control(
module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"], llvm.target_triple = "x86_64-unknown-linux-gnu", llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f80, dense<[128, 128]> : vector<2xi64>>>} {
  llvm.func @whole_array_control(%a : !llvm.ptr, %b : !llvm.ptr) {
    %ma = omp.map.info var_ptr(%a : !llvm.ptr, !llvm.array<2 x i17>) map_clauses(tofrom) capture(ByRef) -> !llvm.ptr
    %mb = omp.map.info var_ptr(%b : !llvm.ptr, !llvm.array<2 x f80>) map_clauses(tofrom) capture(ByRef) -> !llvm.ptr
    omp.target_data map_entries(%ma, %mb : !llvm.ptr, !llvm.ptr) {
      omp.terminator
    }
    llvm.return
  }
}

// -----

// Unbounded scalar maps must not round i1 down to zero bytes or omit padding.
// CHECK: @.offload_sizes = private unnamed_addr constant [3 x i64] [i64 1, i64 4, i64 16]
// CHECK-LABEL: define void @scalar_storage(
module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"], llvm.target_triple = "x86_64-unknown-linux-gnu", llvm.data_layout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128", dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<f80, dense<[128, 128]> : vector<2xi64>>>} {
  llvm.func @scalar_storage(%a : !llvm.ptr, %b : !llvm.ptr, %c : !llvm.ptr) {
    %ma = omp.map.info var_ptr(%a : !llvm.ptr, i1) map_clauses(tofrom) capture(ByRef) -> !llvm.ptr
    %mb = omp.map.info var_ptr(%b : !llvm.ptr, i17) map_clauses(tofrom) capture(ByRef) -> !llvm.ptr
    %mc = omp.map.info var_ptr(%c : !llvm.ptr, f80) map_clauses(tofrom) capture(ByRef) -> !llvm.ptr
    omp.target_data map_entries(%ma, %mb, %mc : !llvm.ptr, !llvm.ptr, !llvm.ptr) {
      omp.terminator
    }
    llvm.return
  }
}
