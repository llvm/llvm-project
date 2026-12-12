// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --input-file=%t.cir %s --check-prefix=CIR
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t-cir.ll
// RUN: FileCheck --input-file=%t-cir.ll %s --check-prefix=LLVM
// RUN: %clang_cc1 -std=c++20 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t.ll
// RUN: FileCheck --input-file=%t.ll %s --check-prefix=LLVM

struct V {
  int v;
  int V::*p;
};
struct E {};
struct X : virtual V {
  int a;
  int X::*q;
};
struct Y : X, virtual E {
  double d;
};

X x{};
Y y{};
X arr[2] = {};

int f() {
  static X s{};
  return s.a;
}

// CIR-DAG: !rec_V = !cir.struct<"V" {data !s32i, data !s64i}>
// CIR-DAG: !rec_X2Ebase = !cir.struct<"X.base" {data !cir.vptr, data !s32i, data !s64i}>
// CIR-DAG: !rec_X = !cir.struct<"X" {data !cir.vptr, data !s32i, data !s64i, data !rec_V}>
// CIR-DAG: !rec_Y = !cir.struct<"Y" {data !rec_X2Ebase, data !cir.double, data !rec_V}>
// CIR-DAG: cir.global external @x = #cir.const_record<{#cir.zero : !cir.vptr, #cir.int<0> : !s32i, #cir.int<-1> : !s64i, #cir.const_record<{#cir.int<0> : !s32i, #cir.int<-1> : !s64i}> : !rec_V}> : !rec_X
// CIR-DAG: cir.global external @y = #cir.const_record<{#cir.const_record<{#cir.zero : !cir.vptr, #cir.int<0> : !s32i, #cir.int<-1> : !s64i}> : !rec_X2Ebase, #cir.fp<0.000000e+00> : !cir.double, #cir.const_record<{#cir.int<0> : !s32i, #cir.int<-1> : !s64i}> : !rec_V}> : !rec_Y
// CIR-DAG: cir.global external @arr = #cir.const_array<[#cir.const_record<{#cir.zero : !cir.vptr, #cir.int<0> : !s32i, #cir.int<-1> : !s64i, #cir.const_record<{#cir.int<0> : !s32i, #cir.int<-1> : !s64i}> : !rec_V}> : !rec_X, #cir.const_record<{#cir.zero : !cir.vptr, #cir.int<0> : !s32i, #cir.int<-1> : !s64i, #cir.const_record<{#cir.int<0> : !s32i, #cir.int<-1> : !s64i}> : !rec_V}> : !rec_X]> : !cir.array<!rec_X x 2>
// CIR-DAG: @_ZZ1fvE1s = #cir.const_record<{#cir.zero : !cir.vptr, #cir.int<0> : !s32i, #cir.int<-1> : !s64i, #cir.const_record<{#cir.int<0> : !s32i, #cir.int<-1> : !s64i}> : !rec_V}> : !rec_X

// LLVM-DAG: @x = global %struct.X { ptr null, i32 0, i64 -1, %struct.V { i32 0, i64 -1 } }, align 8
// LLVM-DAG: @y = global %struct.Y { %struct.X.base { ptr null, i32 0, i64 -1 }, double 0.000000e+00, %struct.V { i32 0, i64 -1 } }, align 8
// LLVM-DAG: @arr = global [2 x %struct.X] [%struct.X { ptr null, i32 0, i64 -1, %struct.V { i32 0, i64 -1 } }, %struct.X { ptr null, i32 0, i64 -1, %struct.V { i32 0, i64 -1 } }], align 16
// LLVM-DAG: @_ZZ1fvE1s = internal global %struct.X { ptr null, i32 0, i64 -1, %struct.V { i32 0, i64 -1 } }, align 8
