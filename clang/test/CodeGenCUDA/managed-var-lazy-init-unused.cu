// A managed variable that is defined but never accessed on the host needs no
// lazy managed runtime initializer.

// RUN: echo "GPU binary" > %t.fatbin
// RUN: %clang_cc1 -triple x86_64-gnu-linux -std=c++11 \
// RUN:   -emit-llvm -o - -x cuda %s -fcuda-include-gpubinary %t.fatbin \
// RUN:   | FileCheck %s

#include "Inputs/cuda.h"

__managed__ int unused_g = 1;

// CHECK-NOT: __cuda_init_managed_rt
// CHECK-NOT: __cuda_managed_rt_inited
