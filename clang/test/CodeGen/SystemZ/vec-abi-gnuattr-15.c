// RUN: %clang_cc1 -triple s390x-ibm-linux -emit-llvm -fzvector -o - %s 2>&1 \
// RUN:   | FileCheck  %s
// RUN: %if cir-enabled %{ %clang_cc1 -fclangir -triple s390x-ibm-linux -emit-llvm -fzvector -o - %s 2>&1 | FileCheck  %s %}
//
// Test the emission of the "s390x-visible-vector-ABI" module flag.

// Defining globally visible function with vector argument.

typedef __attribute__((vector_size(16))) int v4i32;

void fun(v4i32 Arg, v4i32 *Dst) {
  *Dst = Arg;
}

//CHECK: !llvm.module.flags = !{!0{{.*}}}
//CHECK: !0 = !{i32 2, !"s390x-visible-vector-ABI", i32 1}
