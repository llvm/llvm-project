// RUN: %clang_cc1 -triple=x86_64-unknown-linux -emit-llvm %s -o - | FileCheck \
// RUN: -check-prefixes=CHECK-1,OGCG-1 %s
// RUN: %if cir-enabled %{ %clang_cc1 -fclangir -triple=x86_64-unknown-linux -emit-llvm %s -o - | FileCheck -check-prefixes=CHECK-1,LLVMCIR-1 %s %}
// RUN: %clang_cc1 -triple=x86_64-unknown-linux -emit-llvm %s -o - | FileCheck \
// RUN: -check-prefixes=CHECK-2,OGCG-2 %s
// RUN: %if cir-enabled %{ %clang_cc1 -fclangir -triple=x86_64-unknown-linux -emit-llvm %s -o - | FileCheck -check-prefixes=CHECK-2,LLVMCIR-2 %s %}
// RUN: %clang_cc1 -triple=x86_64-unknown-linux -emit-llvm %s -o - | FileCheck \
// RUN: -check-prefixes=CHECK-3,OGCG-3 %s
// RUN: %if cir-enabled %{ %clang_cc1 -fclangir -triple=x86_64-unknown-linux -emit-llvm %s -o - | FileCheck -check-prefixes=CHECK-3,LLVMCIR-3 %s %}

// CHECK-1: [[FOO:%.+]] = type { float }
struct foo {
  float val;
};

template <typename T> struct bar : T {
};

struct baz : bar<foo> {
  // CHECK-1: define{{.*}} float @_ZN3baz3getEv
  // LLVMCIR-1: {{%.+}} = getelementptr inbounds nuw [[FOO]], ptr {{%.+}}, i32 0, i32 0
  // OGCG-1:    {{%.+}} = getelementptr inbounds nuw i8, ptr {{%.+}}, i64 0
  float get() {
    return val;
  }
};

int qux() {
  auto f = baz{};
  return f.get();
}

// CHECK-2: [[F:%.+]] = type { ptr }
struct f {
  void *g;
};

template <typename j> struct k : j {
  // CHECK-2: define{{.*}} void @_ZN1kI1fE1lEv
  // LLVMCIR-2: {{%.+}} = getelementptr inbounds nuw [[F]], ptr {{%.+}}, i32 0, i32 0
  // OGCG-2:    {{%.+}} = getelementptr inbounds nuw i8, ptr {{%.+}}, i64 0
  virtual void l(){ (void)f::g; }
};

k<f> q;

// CHECK-3: [[BASE:%.+]] = type { i32 }
class Base {
protected:
  int member;
};

template <typename Parent>
struct Subclass : public Parent {
  // CHECK-3: define{{.*}} i32 @_ZN8SubclassI4BaseE4funcEv
  // LLVMCIR-3: {{%.+}} = getelementptr inbounds nuw [[BASE]], ptr {{%.+}}, i32 0, i32 0
  // OGCG-3:    {{%.+}} = getelementptr inbounds nuw i8, ptr {{%.+}}, i64 0
  int func() { return Base::member; }
};

using Impl = Subclass<Base>;

int use() {
  Impl i;
  return i.func();
}
