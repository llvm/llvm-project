// RUN: %clang_cc1 -internal-isystem %S/Inputs/include \
// RUN:   -internal-isystem %S/../../lib/Headers/ \
// RUN:   -triple spirv-unknown-vulkan1.3-compute -fconvergent-functions \
// RUN:   -O1 -emit-llvm %s -o - | FileCheck %s
// RUN: %clang_cc1 -internal-isystem %S/Inputs/include \
// RUN:   -internal-isystem %S/../../lib/Headers/ \
// RUN:   -triple spirv64-unknown-vulkan1.3 -O1 -emit-llvm %s -o - \
// RUN: | FileCheck %s

#include <gpuintrin.h>

// CHECK-LABEL: define {{.*}} @num_lanes(
// CHECK:         call {{.*}}i32 @llvm.spv.subgroup.size()
uint32_t num_lanes(void) { return __gpu_num_lanes(); }
