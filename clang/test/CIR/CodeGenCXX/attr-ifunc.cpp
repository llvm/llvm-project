// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -fclangir -emit-cir %s -o %t.cir
// RUN: FileCheck --check-prefix=CIR --input-file=%t.cir %s
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -fclangir -emit-llvm %s -o %t.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t.ll %s
// RUN: %clang_cc1 -std=c++17 -triple x86_64-unknown-linux-gnu -emit-llvm %s -o %t-ogcg.ll
// RUN: FileCheck --check-prefix=LLVM --input-file=%t-ogcg.ll %s

using FunctionPointer = int (*)();

static int implementation() {
  return 42;
}

static FunctionPointer resolver() {
  return implementation;
}

int calculate() __attribute__((ifunc("_ZL8resolverv")));

int caller() {
  return calculate();
}

// CIR-DAG: cir.func{{.*}} @_Z9calculatev() -> !s32i ifunc(@_ZL8resolverv)
// CIR-DAG: cir.func{{.*}} @_ZL8resolverv()
// CIR-DAG: cir.func{{.*}} @_ZL14implementationv()
// CIR-DAG: cir.call @_Z9calculatev()

// LLVM-DAG: @_Z9calculatev = ifunc i32 (), ptr @_ZL8resolverv
// LLVM-DAG: define internal noundef ptr @_ZL8resolverv()
// LLVM-DAG: define internal noundef i32 @_ZL14implementationv()
// LLVM-DAG: call noundef i32 @_Z9calculatev()
