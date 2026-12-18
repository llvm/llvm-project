// Runs the --clangir-offload-merge pipeline for real, up to the steps that need
// the CUDA SDK. The driver predicts the names of the files cir-offload-merge
// writes, so this fails if the two disagree.

// REQUIRES: nvptx-registered-target, x86-registered-target

// RUN: rm -rf %t && mkdir %t
// RUN: %clang --target=x86_64-unknown-linux-gnu -fclangir \
// RUN:   --clangir-offload-merge --offload-arch=sm_80 --offload-device-only -S \
// RUN:   -save-temps=obj -nogpuinc -nogpulib -I%S/Inputs \
// RUN:   --cuda-path=%S/../../Driver/Inputs/CUDA_111/usr/local/cuda \
// RUN:   %s -o %t/device.s
// RUN: FileCheck %s --check-prefix=DEVICE --input-file=%t/device.s

// DEVICE: .visible .entry _Z6kernelPi(

// The host resumes from its own module and embeds the device binary.
// RUN: echo "GPU binary would be here." > %t/device.fatbin
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm -x cir \
// RUN:   %t/offload-merge-pipeline-split-host-x86_64-unknown-linux-gnu.cir \
// RUN:   -foffload-include-binary %t/device.fatbin -o %t/host.ll
// RUN: FileCheck %s --check-prefix=HOST --input-file=%t/host.ll

// HOST: c"GPU binary would be here.
// HOST: call {{.*}}@__cudaRegisterFunction(

#include "cuda.h"

__global__ void kernel(int *p) { *p = 1; }
void host(int *p) { kernel<<<1, 1>>>(p); }
