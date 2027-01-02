// The AIX XL C++ ABI is the Itanium ABI, so member pointers and virtual calls
// must be lowered the same way as by classic codegen. ABI lowering of function
// arguments (e.g. signext) isn't implemented for PowerPC yet, so only
// the parts that don't depend on it are checked.

// RUN: %clang_cc1 -triple powerpc64-ibm-aix -emit-llvm %s -o - | FileCheck %s --check-prefixes=LLVM,AIX64
// RUN: %clang_cc1 -triple powerpc64-ibm-aix -fclangir -emit-llvm %s -o - | FileCheck %s --check-prefixes=LLVM,AIX64
// RUN: %clang_cc1 -triple powerpc-ibm-aix -emit-llvm %s -o - | FileCheck %s --check-prefixes=LLVM,AIX32
// RUN: %clang_cc1 -triple powerpc-ibm-aix -fclangir -emit-llvm %s -o - | FileCheck %s --check-prefixes=LLVM,AIX32

struct B {
  virtual int f();
  int x;
};

int (B::*pm)() = &B::f;
int B::*pd = &B::x;

// AIX64: @pm = global { i64, i64 } { i64 1, i64 0 }
// AIX32: @pm = global { i32, i32 } { i32 1, i32 0 }
// AIX64: @pd = global i64 8
// AIX32: @pd = global i32 4

// LLVM: define {{.*}}@_Z4callP1B(
int call(B *b) { return b->f() + (b->*pm)() + b->*pd; }

// LLVM: define void @_Z5localv()
void local() {
  static int n = 5;
  (void)n;
}
