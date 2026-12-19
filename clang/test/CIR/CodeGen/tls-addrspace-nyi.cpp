// RUN: not %clang_cc1 -triple amdgpu-amd-amdhsa -fclangir -emit-cir %s \
// RUN:   -o /dev/null 2>&1 | FileCheck %s

// CHECK: error: ClangIR code gen Not Yet Implemented: setGlobalTlsReferences: non-default address space
__attribute__((address_space(1))) thread_local int tls;
