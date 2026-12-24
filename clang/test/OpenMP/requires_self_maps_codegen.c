// requires self_maps implies unified_shared_memory: the requires entry carries
// both bits (0x040 | 0x008), and a declare-target variable is reached through
// its reference pointer, as under unified_shared_memory.

// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=60 -triple x86_64-unknown-linux-gnu -fopenmp-targets=x86_64-unknown-linux-gnu -emit-llvm %s -o - -DSELF_MAPS | FileCheck %s --check-prefix=SELF
// RUN: %clang_cc1 -verify -fopenmp -fopenmp-version=60 -triple x86_64-unknown-linux-gnu -fopenmp-targets=x86_64-unknown-linux-gnu -emit-llvm %s -o - | FileCheck %s --check-prefix=USM

// RUN: %clang_cc1 -verify=sm35 -fopenmp -fopenmp-version=60 -triple nvptx64-nvidia-cuda -fopenmp-targets=nvptx64-nvidia-cuda -target-cpu sm_35 -fopenmp-is-target-device -emit-llvm %s -o /dev/null -DSELF_MAPS

// expected-no-diagnostics

#ifdef SELF_MAPS
#pragma omp requires self_maps // sm35-error {{target architecture 'sm_35' does not support unified addressing}}
#else
#pragma omp requires unified_shared_memory
#endif

int x;
#pragma omp declare target enter(x)

void f(void) {
#pragma omp target
  x = 1;
}

// SELF: @x_decl_tgt_ref_ptr = weak global ptr @x
// SELF: @.offloading.entry..requires = {{.*}} i64 72, ptr null }
// USM:  @x_decl_tgt_ref_ptr = weak global ptr @x
// USM:  @.offloading.entry..requires = {{.*}} i64 8, ptr null }
