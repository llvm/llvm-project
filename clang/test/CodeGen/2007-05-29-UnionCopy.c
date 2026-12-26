// RUN: %clang_cc1 -emit-llvm -o - %s | FileCheck %s

// CHECK-LABEL: @check(
// CHECK: call void @llvm.memcpy.p0.p0.i{{32|64}}(ptr align 4 %{{.*}}, ptr align 4 %{{.*}}, i{{32|64}} 8, i1 false)

// PR1421

struct A {
  char c;
  int i;
};

struct B {
  int c;
  unsigned char x;
};

union U { struct A a; struct B b; };

void check(union U *u, union U *v) {
  *u = *v;
}
