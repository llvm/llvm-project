// RUN: mlir-translate -mlir-to-llvmir %s | FileCheck %s

// Pointer and array locators use the same allocation stride for each element.
// As with static maps, use llvm.data_layout even without a DLTI specification.
// With this layout f80 occupies twelve bytes, including ABI padding.
module attributes {omp.target_triples = ["amdgcn-amd-amdhsa"], llvm.data_layout = "e-f80:32"} {
  omp.declare_mapper @pointer_locator : !llvm.struct<"pointer_record", (ptr)> {
  ^bb0(%arg : !llvm.ptr):
    %zero = llvm.mlir.constant(0 : i64) : i64
    %one = llvm.mlir.constant(1 : i64) : i64
    %last = llvm.mlir.constant(3 : i64) : i64
    %it = omp.iterator(%iv : i64) = (%zero to %last step %one) {
      %field = llvm.getelementptr %arg[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"pointer_record", (ptr)>
      %base = llvm.load %field : !llvm.ptr -> !llvm.ptr
      %bounds = omp.map.bounds lower_bound(%iv : i64) upper_bound(%iv : i64) stride(%one : i64) start_idx(%zero : i64)
      %map = omp.map.info var_ptr(%base : !llvm.ptr, f80) map_clauses(tofrom) capture(ByRef) bounds(%bounds) -> !llvm.ptr
      omp.yield(%map : !llvm.ptr)
    } inclusive -> !omp.iterated<!llvm.ptr>
    omp.declare_mapper.info map_iterated(%it : !omp.iterated<!llvm.ptr>)
  }

  omp.declare_mapper @array_locator : !llvm.struct<"array_record", (array<4 x f80>)> {
  ^bb0(%arg : !llvm.ptr):
    %zero = llvm.mlir.constant(0 : i64) : i64
    %one = llvm.mlir.constant(1 : i64) : i64
    %last = llvm.mlir.constant(3 : i64) : i64
    %it = omp.iterator(%iv : i64) = (%zero to %last step %one) {
      %field = llvm.getelementptr %arg[0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"array_record", (array<4 x f80>)>
      %bounds = omp.map.bounds lower_bound(%iv : i64) upper_bound(%iv : i64) stride(%one : i64) start_idx(%zero : i64)
      %map = omp.map.info var_ptr(%field : !llvm.ptr, !llvm.array<4 x f80>) map_clauses(tofrom) capture(ByRef) bounds(%bounds) -> !llvm.ptr
      omp.yield(%map : !llvm.ptr)
    } inclusive -> !omp.iterated<!llvm.ptr>
    omp.declare_mapper.info map_iterated(%it : !omp.iterated<!llvm.ptr>)
  }

  llvm.func @map_iterated_storage(%pointer : !llvm.ptr, %array : !llvm.ptr) {
    %mp = omp.map.info var_ptr(%pointer : !llvm.ptr, !llvm.struct<"pointer_record", (ptr)>) map_clauses(tofrom) capture(ByRef) mapper(@pointer_locator) -> !llvm.ptr
    %ma = omp.map.info var_ptr(%array : !llvm.ptr, !llvm.struct<"array_record", (array<4 x f80>)>) map_clauses(tofrom) capture(ByRef) mapper(@array_locator) -> !llvm.ptr
    omp.target_data map_entries(%mp, %ma : !llvm.ptr, !llvm.ptr) {
      omp.terminator
    }
    llvm.return
  }
}

// Both the span pre-pass and the component push use the allocation stride.
// CHECK-LABEL: define internal void @.omp_mapper.pointer_locator
// CHECK: omp_mapper.iterspan.body:
// CHECK: mul i64 {{.*}}, 12
// CHECK: omp_mapper.iterator.body:
// CHECK: getelementptr inbounds x86_fp80
// CHECK: %[[POINTER_SIZE:.*]] = mul i64 {{.*}}, 12
// CHECK: call void @__tgt_push_mapper_component({{.*}}i64 %[[POINTER_SIZE]],

// CHECK-LABEL: define internal void @.omp_mapper.array_locator
// CHECK: omp_mapper.iterspan.body:
// CHECK: mul i64 {{.*}}, 12
// CHECK: omp_mapper.iterator.body:
// CHECK: getelementptr inbounds [4 x x86_fp80]
// CHECK: %[[ARRAY_SIZE:.*]] = mul i64 {{.*}}, 12
// CHECK: call void @__tgt_push_mapper_component({{.*}}i64 %[[ARRAY_SIZE]],
