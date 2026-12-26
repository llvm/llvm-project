// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -aux-triple amdgcn-amd-amdhsa \
// RUN:   -x hip -fhip-new-launch-api -fclangir -emit-cir \
// RUN:   -mmlir --mlir-print-ir-before=cir-lowering-prepare %s -o /dev/null 2>&1 \
// RUN:   | FileCheck --check-prefix=CIR %s
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -aux-triple amdgcn-amd-amdhsa \
// RUN:   -x hip -fhip-new-launch-api -fclangir -emit-llvm %s -o - \
// RUN:   | FileCheck --check-prefix=LLVM %s
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -aux-triple amdgcn-amd-amdhsa \
// RUN:   -x hip -fhip-new-launch-api -emit-llvm %s -o - \
// RUN:   | FileCheck --check-prefix=LLVM %s
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -aux-triple amdgcn-amd-amdhsa \
// RUN:   -x hip -fhip-new-launch-api -fgpu-rdc -fclangir -emit-llvm %s -o - \
// RUN:   | FileCheck --check-prefix=RDC %s
// RUN: %clang_cc1 -triple x86_64-pc-windows-msvc -aux-triple amdgcn-amd-amdhsa \
// RUN:   -x hip -fhip-new-launch-api -fgpu-rdc -emit-llvm %s -o - \
// RUN:   | FileCheck --check-prefix=RDC %s

// Kernels are registered under their device-side name, not the host one.

// Not Inputs/cuda.h, as ClangIR cannot emit its dim3 constructor for MSVC yet.
#define __global__ __attribute__((global))
struct dim3 { unsigned x, y, z; };
typedef struct hipStream *hipStream_t;
typedef enum hipError {} hipError_t;
extern "C" hipError_t hipLaunchKernel(const void *func, dim3 gridDim,
                                      dim3 blockDim, void **args,
                                      decltype(sizeof(0)) sharedMem,
                                      hipStream_t stream);

__global__ void foo() {}

// CIR: cu.kernel_name = #cir.cu.kernel_name<"_Z3foov", handle = @"?foo@@YAXXZ">

// LLVM: @[[NAME:[^ ]+]] = private {{.*}}c"_Z3foov\00"
// LLVM: call i32 @__hipRegisterFunction(ptr %{{.*}}, ptr @"?foo@@YAXXZ", ptr @[[NAME]], ptr @[[NAME]],

// RDC: @.offloading.entry_name = internal unnamed_addr constant [8 x i8] c"_Z3foov\00"
// RDC: @.offloading.entry._Z3foov = weak constant %struct.__tgt_offload_entry { i64 0, i16 1, i16 4, i32 0, ptr @"?foo@@YAXXZ", ptr @.offloading.entry_name,
