// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s -check-prefix=CIR
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s -check-prefix=LLVM
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s -check-prefix=LLVM

// Constant vectors of bool are folded like 1-bit integers.

typedef bool vb4 __attribute__((ext_vector_type(4)));
typedef int vi4 __attribute__((ext_vector_type(4)));

vb4 bool_result;
vi4 int_result;

void cmp() {
  constexpr vb4 a = {true, false, true, false};
  constexpr vb4 b = {true, true, false, false};
  bool_result = a < b;
}

// CIR-LABEL: cir.func{{.*}} @_Z3cmpv()
// CIR: cir.const #cir.const_vector<[#false, #true, #false, #false]> : !cir.vector<4 x !cir.bool>

// LLVM-LABEL: define{{.*}} @_Z3cmpv()
// LLVM: store i8 2, ptr @bool_result

void ternary() {
  constexpr vb4 cond = {true, false, true, false};
  constexpr vi4 a = {1, 2, 3, 4};
  constexpr vi4 b = {5, 6, 7, 8};
  int_result = cond ? a : b;
}

// CIR-LABEL: cir.func{{.*}} @_Z7ternaryv()
// CIR: cir.const #cir.const_vector<[#cir.int<1> : !s32i, #cir.int<6> : !s32i, #cir.int<3> : !s32i, #cir.int<8> : !s32i]> : !cir.vector<4 x !s32i>

// LLVM-LABEL: define{{.*}} @_Z7ternaryv()
// LLVM: store <4 x i32> <i32 1, i32 6, i32 3, i32 8>, ptr @int_result
