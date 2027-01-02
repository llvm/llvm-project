// Test that a managed variable gets exactly one NVVM "managed" annotation,
// both for a definition and for an extern declaration.

// RUN: %clang_cc1 -triple nvptx -fcuda-is-device -std=c++11 \
// RUN:   -emit-llvm -o - -x cuda %s | FileCheck %s --check-prefix=DEF
//
// RUN: %clang_cc1 -triple nvptx -fcuda-is-device -std=c++11 -DEXTERN_ONLY \
// RUN:   -emit-llvm -o - -x cuda %s | FileCheck %s --check-prefix=EXTERN

#include "Inputs/cuda.h"

// The declaration and the definition both go through setTargetAttributes;
// using the variable before its definition triggers the second call earlier.
extern __managed__ int x;
extern __managed__ int a[];
__device__ int use() { return x + a[0]; }

#ifndef EXTERN_ONLY
__managed__ int x = 1;
__managed__ int a[10] = {1};
#endif

// DEF: !nvvm.annotations = !{![[M1:[0-9]+]], ![[M2:[0-9]+]]}{{$}}
// DEF-DAG: ![[M1]] = !{ptr addrspace(1) @x, !"managed", i32 1}
// DEF-DAG: ![[M2]] = !{ptr addrspace(1) @a, !"managed", i32 1}

// EXTERN: !nvvm.annotations = !{![[M1:[0-9]+]], ![[M2:[0-9]+]]}{{$}}
// EXTERN-DAG: ![[M1]] = !{ptr addrspace(1) @x, !"managed", i32 1}
// EXTERN-DAG: ![[M2]] = !{ptr addrspace(1) @a, !"managed", i32 1}
