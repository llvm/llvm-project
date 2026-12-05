// RUN: %clang_cc1 -triple x86_64-unknown-linux -fsanitize=cfi-vcall -fno-sanitize-cfi-cross-dso \
// RUN:   -emit-llvm -o - %s | FileCheck %s --check-prefixes=CFI-HIDDEN
// RUN: %clang_cc1 -triple x86_64-unknown-linux -fsanitize=cfi-vcall -fsanitize-cfi-cross-dso \
// RUN:   -emit-llvm -o - %s | FileCheck %s --check-prefixes=CFI-PUBLIC

// Check that a type test is emitted for a hidden visibility base class when
// a virtual function is called through an object of a derived class type and
// it would not be emitted for the derived class due to its visibility.

struct __attribute__((visibility("hidden"))) Base { virtual void f(); };
struct __attribute__((visibility("default"))) Derived : Base { int value; };

// CFI-HIDDEN-LABEL: define{{.*}} void @_Z4testP7Derived(
// CFI-HIDDEN: call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTS4Base")

// CFI-PUBLIC-LABEL: define{{.*}} void @_Z4testP7Derived(
// CFI-PUBLIC:  call i1 @llvm.type.test(ptr {{.*}}, metadata !"_ZTS7Derived")

void test(Derived *p) { p->f(); }
