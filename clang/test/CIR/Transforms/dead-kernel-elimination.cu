// End-to-end dead kernel elimination: real CIRGen output for host and device
// TUs, merged into a cir.offload.container. The merge tool runs the
// offload-container passes (DKE) by default, so the combined container comes
// out with the dead kernels already removed.

// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -aux-triple nvptx64-nvidia-cuda \
// RUN:   -target-sdk-version=9.2 -x cuda -I %S/../CodeGenCUDA/Inputs \
// RUN:   -emit-cir=pristine %s -o %t-host.cir
// RUN: %clang_cc1 -triple nvptx64-nvidia-cuda -target-sdk-version=9.2 -fcuda-is-device \
// RUN:   -x cuda -I %S/../CodeGenCUDA/Inputs -emit-cir=pristine %s -o %t-dev.cir
// RUN: cir-offload-merge -combine -opt %t-host.cir %t-dev.cir \
// RUN:   -o %t-combined.cir
// RUN: FileCheck %s --input-file=%t-combined.cir
// RUN: FileCheck %s --check-prefix=DEAD --input-file=%t-combined.cir

// A launched kernel and an externally-linked kernel (which another TU may launch
// through its external host stub) survive; the static and anonymous-namespace
// kernels that are never launched here are removed device-side.
// CHECK-DAG: cir.func{{.*}} @_Z4livev() cc(ptx_kernel)
// CHECK-DAG: cir.func{{.*}} @_Z10ext_unusedv() cc(ptx_kernel)
// DEAD-NOT: dead_static
// DEAD-NOT: dead_anon

#include "cuda.h"

__global__ void live() {}
static __global__ void dead_static() {}
namespace {
__global__ void dead_anon() {}
} // namespace
__global__ void ext_unused() {}

void host() { live<<<1, 1>>>(); }