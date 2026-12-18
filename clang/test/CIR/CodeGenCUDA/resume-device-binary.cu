// A CUDA/HIP host module emitted before the device binary existed gets the
// binary named by -foffload-include-binary when cc1 resumes it from .cir, and
// lowering then registers its kernels.

// RUN: echo -n "GPU binary would be here." > %t.fatbin

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -aux-triple nvptx64-nvidia-cuda \
// RUN:   -target-sdk-version=9.2 -x cuda -I %S/Inputs -emit-cir=pristine %s \
// RUN:   -o %t-cuda-host.cir
// RUN: FileCheck %s --check-prefix=NOATTR --input-file=%t-cuda-host.cir
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-cir=pristine \
// RUN:   -foffload-include-binary %t.fatbin %t-cuda-host.cir -o - \
// RUN:   | FileCheck %s --check-prefix=ATTR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm \
// RUN:   -foffload-include-binary %t.fatbin %t-cuda-host.cir -o - \
// RUN:   | FileCheck %s --check-prefix=CUDA-REG

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -aux-triple amdgcn-amd-amdhsa \
// RUN:   -target-sdk-version=9.2 -fhip-new-launch-api \
// RUN:   -x hip -I %S/Inputs -emit-cir=pristine %s -o %t-hip-host.cir
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm \
// RUN:   -foffload-include-binary %t.fatbin %t-hip-host.cir -o - \
// RUN:   | FileCheck %s --check-prefix=HIP-REG

// A device module never gets the binary.
// RUN: %clang_cc1 -triple nvptx64-nvidia-cuda -target-sdk-version=9.2 \
// RUN:   -fcuda-is-device -x cuda -I %S/Inputs -emit-cir=pristine %s \
// RUN:   -o %t-cuda-device.cir
// RUN: %clang_cc1 -triple nvptx64-nvidia-cuda -emit-cir=pristine \
// RUN:   -foffload-include-binary %t.fatbin %t-cuda-device.cir -o - \
// RUN:   | FileCheck %s --check-prefix=NOATTR

// A module that already has a binary keeps it.
// RUN: echo -n "Another binary." > %t-other.fatbin
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -aux-triple nvptx64-nvidia-cuda \
// RUN:   -target-sdk-version=9.2 -x cuda -I %S/Inputs -emit-cir=pristine %s \
// RUN:   -foffload-include-binary %t.fatbin -o %t-has-binary.cir
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-cir=pristine \
// RUN:   -foffload-include-binary %t-other.fatbin %t-has-binary.cir -o - \
// RUN:   | FileCheck %s --check-prefix=ATTR

// RUN: not %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-cir=pristine \
// RUN:   -foffload-include-binary %t-missing.fatbin %t-cuda-host.cir -o - 2>&1 \
// RUN:   | FileCheck %s --check-prefix=ERR

#include "cuda.h"

__global__ void kernel() {}

// ATTR: cir.cu.device_binary = "GPU binary would be here." : !cir.array<!u8i x 25>
// NOATTR-NOT: cir.cu.device_binary
// CUDA-REG: call i32 @__cudaRegisterFunction(ptr %{{.*}}, ptr @_Z21__device_stub__kernelv,
// HIP-REG: call i32 @__hipRegisterFunction(ptr %{{.*}}, ptr @_Z6kernelv,
// ERR: error: cannot open file '{{.*}}missing.fatbin'
