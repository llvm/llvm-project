// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -debug-info-kind=limited \
// RUN:   -emit-llvm %s -o - | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -debug-info-kind=limited \
// RUN:   -emit-llvm -DBRACED %s -o - | FileCheck %s

struct T {
  T(int);
  ~T();
};

void test(bool b) {
#ifdef BRACED
  if (b) {
    T object(17);
  }
#else
  if (b)
    T object(17);
#endif
}

// CHECK: call void @_ZN1TC1Ei{{.*}}!dbg ![[CTOR:[0-9]+]]
// CHECK: call void @_ZN1TD1Ev{{.*}}!dbg ![[DTOR:[0-9]+]]
// CHECK-DAG: !DILocalVariable(name: "object", scope: ![[ARM:[0-9]+]],
// CHECK-DAG: ![[ARM]] = distinct !DILexicalBlock(scope: ![[IF:[0-9]+]],
// CHECK-DAG: ![[CTOR]] = !DILocation({{.*}}scope: ![[ARM]])
// CHECK-DAG: ![[DTOR]] = !DILocation({{.*}}scope: ![[IF]])
