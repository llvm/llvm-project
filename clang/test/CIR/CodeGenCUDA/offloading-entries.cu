// RUN: %clang_cc1 -std=c++11 -triple x86_64-unknown-linux-gnu -fgpu-rdc \
// RUN:   -target-sdk-version=9.2 -x cuda -fclangir -emit-cir %s -o %t.cuda.cir
// RUN: FileCheck --check-prefix=CIR-CUDA --input-file=%t.cuda.cir %s \
// RUN:   --implicit-check-not=module_ctor
// RUN: %clang_cc1 -std=c++11 -triple x86_64-unknown-linux-gnu -fgpu-rdc \
// RUN:   -target-sdk-version=9.2 -x cuda -fclangir -emit-llvm %s -o %t.cuda.cir.ll
// RUN: FileCheck --check-prefixes=LLVM,CUDA --input-file=%t.cuda.cir.ll %s \
// RUN:   --implicit-check-not=module_ctor
// RUN: %clang_cc1 -std=c++11 -triple x86_64-unknown-linux-gnu -fgpu-rdc \
// RUN:   -target-sdk-version=9.2 -x cuda -emit-llvm %s -o %t.cuda.ll
// RUN: FileCheck --check-prefixes=LLVM,CUDA --input-file=%t.cuda.ll %s \
// RUN:   --implicit-check-not=module_ctor

// RUN: %clang_cc1 -std=c++11 -triple x86_64-unknown-linux-gnu -fgpu-rdc \
// RUN:   -fhip-new-launch-api -x hip -fclangir -emit-cir %s -o %t.hip.cir
// RUN: FileCheck --check-prefix=CIR-HIP --input-file=%t.hip.cir %s \
// RUN:   --implicit-check-not=module_ctor
// RUN: %clang_cc1 -std=c++11 -triple x86_64-unknown-linux-gnu -fgpu-rdc \
// RUN:   -fhip-new-launch-api -x hip -fclangir -emit-llvm %s -o %t.hip.cir.ll
// RUN: FileCheck --check-prefixes=LLVM,HIP --input-file=%t.hip.cir.ll %s \
// RUN:   --implicit-check-not=module_ctor
// RUN: %clang_cc1 -std=c++11 -triple x86_64-unknown-linux-gnu -fgpu-rdc \
// RUN:   -fhip-new-launch-api -x hip -emit-llvm %s -o %t.hip.ll
// RUN: FileCheck --check-prefixes=LLVM,HIP --input-file=%t.hip.ll %s \
// RUN:   --implicit-check-not=module_ctor

// No module ctor is built, so the fat binary is not read.
// RUN: %clang_cc1 -std=c++11 -triple x86_64-unknown-linux-gnu -fgpu-rdc \
// RUN:   -target-sdk-version=9.2 -fcuda-include-gpubinary %t.nonexistent \
// RUN:   -x cuda -fclangir -emit-llvm %s -o - | FileCheck --check-prefixes=LLVM,CUDA %s

// RUN: not %clang_cc1 -std=c++11 -triple x86_64-unknown-linux-gnu -fgpu-rdc \
// RUN:   --cuda-emit-nvcc-abi -target-sdk-version=9.2 -x cuda -fclangir -emit-cir %s -o /dev/null 2>&1 \
// RUN:   | FileCheck --check-prefix=NVCC-ABI %s

#include "Inputs/cuda.h"

__global__ void foo() {}
__global__ void kernel() {}

// NVCC-ABI: error: ClangIR code gen Not Yet Implemented: CIRGenNVCUDARuntime: NVCC ABI with relocatable device code

// CIR-CUDA: module {{.*}} attributes {cir.cu.offload_entries = [
// CIR-CUDA-SAME: #cir.cu.offload_entry<kind = 2, addr = @_Z18__device_stub__foov, name = "_Z3foov", size = 0, flags = 0, data = 0>,
// CIR-CUDA-SAME: #cir.cu.offload_entry<kind = 2, addr = @_Z21__device_stub__kernelv, name = "_Z6kernelv", size = 0, flags = 0, data = 0>]

// CIR-HIP: module {{.*}} attributes {cir.cu.offload_entries = [
// CIR-HIP-SAME: #cir.cu.offload_entry<kind = 4, addr = @_Z3foov, name = "_Z3foov", size = 0, flags = 0, data = 0>,
// CIR-HIP-SAME: #cir.cu.offload_entry<kind = 4, addr = @_Z6kernelv, name = "_Z6kernelv", size = 0, flags = 0, data = 0>]

// LLVM: @.offloading.entry_name = internal unnamed_addr constant [8 x i8] c"_Z3foov\00", section ".llvm.rodata.offloading"
// CUDA: @.offloading.entry._Z3foov = weak constant %struct.__tgt_offload_entry { i64 0, i16 1, i16 2, i32 0, ptr @_Z18__device_stub__foov, ptr @.offloading.entry_name, i64 0, i64 0, ptr null }, section "llvm_offload_entries"
// HIP: @.offloading.entry._Z3foov = weak constant %struct.__tgt_offload_entry { i64 0, i16 1, i16 4, i32 0, ptr @_Z3foov, ptr @.offloading.entry_name, i64 0, i64 0, ptr null }, section "llvm_offload_entries"
// LLVM: @.offloading.entry_name.1 = internal unnamed_addr constant [11 x i8] c"_Z6kernelv\00", section ".llvm.rodata.offloading"
// CUDA: @.offloading.entry._Z6kernelv = weak constant %struct.__tgt_offload_entry { i64 0, i16 1, i16 2, i32 0, ptr @_Z21__device_stub__kernelv, ptr @.offloading.entry_name.1, i64 0, i64 0, ptr null }, section "llvm_offload_entries"
// HIP: @.offloading.entry._Z6kernelv = weak constant %struct.__tgt_offload_entry { i64 0, i16 1, i16 4, i32 0, ptr @_Z6kernelv, ptr @.offloading.entry_name.1, i64 0, i64 0, ptr null }, section "llvm_offload_entries"
// LLVM: !llvm.offloading.symbols = !{![[S0:[0-9]+]], ![[S1:[0-9]+]]}
// LLVM: ![[S0]] = !{ptr @.offloading.entry_name}
// LLVM: ![[S1]] = !{ptr @.offloading.entry_name.1}
