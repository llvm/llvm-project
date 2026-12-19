// Under unified shared memory the offload entry of a declare-target variable
// describes its device reference pointer (Size = 8); the size of the variable
// itself goes in the entry's Data field. That is sizeof(), i.e. the allocation
// size, not the store size: x86_fp80 stores 10 bytes but occupies 16.
// Without unified shared memory Data stays 0.

// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=60 -triple x86_64-unknown-linux-gnu -fopenmp-targets=amdgcn-amd-amdhsa -emit-llvm %s -o - -DUSM | FileCheck %s --check-prefix=USM
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=60 -triple x86_64-unknown-linux-gnu -fopenmp-targets=amdgcn-amd-amdhsa -emit-llvm %s -o - | FileCheck %s --check-prefix=NOUSM

// expected-no-diagnostics

#ifdef USM
#pragma omp requires unified_shared_memory
#endif

int i;
long double ld;
int arr[3];
struct S { double d; char c; } s;
#pragma omp declare target enter(i, ld, arr, s)

//   offload entry { ..., Address, Name, Size, Data, ... }
// USM-DAG: @.offloading.entry.i_decl_tgt_ref_ptr = weak constant %struct.__tgt_offload_entry { i64 0, i16 1, i16 1, i32 0, ptr @i_decl_tgt_ref_ptr, ptr @{{.*}}, i64 8, i64 4, ptr null }
// USM-DAG: @.offloading.entry.ld_decl_tgt_ref_ptr = weak constant %struct.__tgt_offload_entry { i64 0, i16 1, i16 1, i32 0, ptr @ld_decl_tgt_ref_ptr, ptr @{{.*}}, i64 8, i64 16, ptr null }
// USM-DAG: @.offloading.entry.arr_decl_tgt_ref_ptr = weak constant %struct.__tgt_offload_entry { i64 0, i16 1, i16 1, i32 0, ptr @arr_decl_tgt_ref_ptr, ptr @{{.*}}, i64 8, i64 12, ptr null }
// USM-DAG: @.offloading.entry.s_decl_tgt_ref_ptr = weak constant %struct.__tgt_offload_entry { i64 0, i16 1, i16 1, i32 0, ptr @s_decl_tgt_ref_ptr, ptr @{{.*}}, i64 8, i64 16, ptr null }

// NOUSM-DAG: @.offloading.entry.i = weak constant %struct.__tgt_offload_entry { i64 0, i16 1, i16 1, i32 0, ptr @i, ptr @{{.*}}, i64 {{[0-9]+}}, i64 0, ptr null }
// NOUSM-DAG: @.offloading.entry.ld = weak constant %struct.__tgt_offload_entry { i64 0, i16 1, i16 1, i32 0, ptr @ld, ptr @{{.*}}, i64 {{[0-9]+}}, i64 0, ptr null }
// NOUSM-DAG: @.offloading.entry.arr = weak constant %struct.__tgt_offload_entry { i64 0, i16 1, i16 1, i32 0, ptr @arr, ptr @{{.*}}, i64 {{[0-9]+}}, i64 0, ptr null }
// NOUSM-DAG: @.offloading.entry.s = weak constant %struct.__tgt_offload_entry { i64 0, i16 1, i16 1, i32 0, ptr @s, ptr @{{.*}}, i64 {{[0-9]+}}, i64 0, ptr null }

void use(void) {
#pragma omp target
  {
    i = 1;
    ld = 2;
    arr[0] = 3;
    s.c = 4;
  }
}
