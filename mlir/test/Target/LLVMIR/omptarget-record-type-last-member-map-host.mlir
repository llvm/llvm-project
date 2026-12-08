// RUN: mlir-translate -mlir-to-llvmir %s | FileCheck %s

// This test checks that, when a record type is mapped in full together with
// some of its members, no entry is emitted for the part of the record type
// that follows the last mapped member if that member is the last one of the
// record type. Such an entry would have a size of zero and an address one past
// the end of the record type, which the runtime could take for a part of an
// unrelated mapping.

module attributes {llvm.target_triple = "x86_64-unknown-linux-gnu", omp.is_gpu = false, omp.is_target_device = false, omp.target_triples = ["amdgcn-amd-amdhsa"]} {
  llvm.func @_QQmain() {
    %0 = llvm.mlir.constant(1 : i64) : i64
    %1 = llvm.alloca %0 x !llvm.struct<"_QFTdtype", (f32, i32, i32)> : (i64) -> !llvm.ptr
    %2 = llvm.getelementptr %1[0, 1] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"_QFTdtype", (f32, i32, i32)>
    %3 = omp.map.info var_ptr(%2 : !llvm.ptr, i32) map_clauses(tofrom) capture(ByRef) -> !llvm.ptr
    %4 = llvm.getelementptr %1[0, 2] : (!llvm.ptr) -> !llvm.ptr, !llvm.struct<"_QFTdtype", (f32, i32, i32)>
    %5 = omp.map.info var_ptr(%4 : !llvm.ptr, i32) map_clauses(tofrom) capture(ByRef) -> !llvm.ptr
    %6 = omp.map.info var_ptr(%1 : !llvm.ptr, !llvm.struct<"_QFTdtype", (f32, i32, i32)>) map_clauses(to) capture(ByRef) members(%3, %5 : [1], [2] : !llvm.ptr, !llvm.ptr) -> !llvm.ptr
    omp.target kernel_type(generic) map_entries(%6 -> %arg0, %3 -> %arg1, %5 -> %arg2 : !llvm.ptr, !llvm.ptr, !llvm.ptr) {
      omp.terminator
    }
    llvm.return
  }
}

// The entries are: the record type, the part before the first mapped member,
// the part between the two mapped members, and the two mapped members. There is
// no entry for the part after the second mapped member.

// CHECK: @.offload_sizes = private unnamed_addr constant [6 x i64] [i64 0, i64 0, i64 0, i64 4, i64 4, i64 0]
// CHECK: @.offload_maptypes = private unnamed_addr constant [6 x i64] [i64 33, i64 281474976710657, i64 281474976710657, i64 281474976710659, i64 281474976710659, i64 288]

// CHECK: %[[ALLOCA:.*]] = alloca %_QFTdtype, i64 1, align 8
// CHECK: %[[MEMBER_1:.*]] = getelementptr %_QFTdtype, ptr %[[ALLOCA]], i32 0, i32 1
// CHECK: %[[MEMBER_2:.*]] = getelementptr %_QFTdtype, ptr %[[ALLOCA]], i32 0, i32 2

// CHECK: %[[MEMBER_1_END:.*]] = getelementptr i32, ptr %[[MEMBER_1]], i32 1

// CHECK: %[[BASEPTR:.*]] = getelementptr inbounds [6 x ptr], ptr %.offload_baseptrs, i32 0, i32 1
// CHECK: store ptr %[[ALLOCA]], ptr %[[BASEPTR]], align 8
// CHECK: %[[PTRS:.*]] = getelementptr inbounds [6 x ptr], ptr %.offload_ptrs, i32 0, i32 1
// CHECK: store ptr %[[ALLOCA]], ptr %[[PTRS]], align 8

// CHECK: %[[BASEPTR:.*]] = getelementptr inbounds [6 x ptr], ptr %.offload_baseptrs, i32 0, i32 2
// CHECK: store ptr %[[ALLOCA]], ptr %[[BASEPTR]], align 8
// CHECK: %[[PTRS:.*]] = getelementptr inbounds [6 x ptr], ptr %.offload_ptrs, i32 0, i32 2
// CHECK: store ptr %[[MEMBER_1_END]], ptr %[[PTRS]], align 8

// CHECK: %[[BASEPTR:.*]] = getelementptr inbounds [6 x ptr], ptr %.offload_baseptrs, i32 0, i32 3
// CHECK: store ptr %[[ALLOCA]], ptr %[[BASEPTR]], align 8
// CHECK: %[[PTRS:.*]] = getelementptr inbounds [6 x ptr], ptr %.offload_ptrs, i32 0, i32 3
// CHECK: store ptr %[[MEMBER_1]], ptr %[[PTRS]], align 8

// CHECK: %[[BASEPTR:.*]] = getelementptr inbounds [6 x ptr], ptr %.offload_baseptrs, i32 0, i32 4
// CHECK: store ptr %[[ALLOCA]], ptr %[[BASEPTR]], align 8
// CHECK: %[[PTRS:.*]] = getelementptr inbounds [6 x ptr], ptr %.offload_ptrs, i32 0, i32 4
// CHECK: store ptr %[[MEMBER_2]], ptr %[[PTRS]], align 8
